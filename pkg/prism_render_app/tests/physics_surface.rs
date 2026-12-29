//! Real fixed-step MPM → native Mesh → RenderMesh buffers → cull → draw queue.
#![cfg(feature = "physics")]

use std::sync::Arc;
use std::time::Duration;

use prism_app::{App, TimeUpdateStrategy};
use prism_asset::{AssetServer, Assets};
use prism_ecs::prelude::Entity;
use prism_math::{Frustum, Mat4, Plane, Vec3};
use prism_mesh::{Mesh, VertexAttributeValues};
use prism_physics_ecs::core::mpm::{Grid, MaterialPoints, MpmConfig, MpmMaterial, MpmSolver};
use prism_physics_ecs::core::soft::body::SoftBody;
use prism_physics_ecs::core::soft::topology::{TearableMesh, TopologyTearingConfig};
use prism_physics_ecs::core::soft::{ParticleHandle, SoftSolverConfig};
use prism_physics_ecs::{
    M15TopologyBridgePlugin, MpmBinding, MpmRuntimeResource, MpmSurfaceConfig, MpmSurfaceSnapshot,
    PhysicsBindings, PhysicsWorldResource, PrismPhysicsPlugin, SoftBodyBinding,
    Vec3 as PhysicsVec3,
};
use prism_render_app::visibility::{
    GeometryHandle, LocalBounds, PrismCamera, PrismFrustum, PrismRenderScene, PrismRenderable,
    PrismVisibilityPlugin,
};
use prism_render_app::{
    AssetSyncStats, M15TopologySurfacePlugin, NativeGeometryGpuState, NativeSceneGpuState,
    PhysicsSurface, PhysicsSurfaceBinding, PhysicsSurfacePlugin, PhysicsSurfaceRuntime,
    PrismRenderPlugin, RenderApp, RenderAppConfig, RenderAssets, RenderFrameStats, RenderMaterials,
    RenderMesh, SceneRegistry,
};
use prism_render_architecture::geometry::GeometryRecord;
use prism_render_driver::Extent3d;
use prism_render_driver_null::NullInstance;
use prism_render_material::fallback_material_record;
use prism_transform::{GlobalTransform, Transform};

fn solver() -> MpmSolver {
    let mut particles = MaterialPoints::new();
    particles.spawn(
        PhysicsVec3::new(0.9, 1.2, 0.9),
        PhysicsVec3::ZERO,
        1.0,
        1.0e-3,
    );
    MpmSolver::new(
        particles,
        Grid::new(16, 16, 16, 0.1, PhysicsVec3::ZERO),
        MpmMaterial::default(),
        MpmConfig::new(1.0e-3, PhysicsVec3::new(0.0, -9.81, 0.0)),
    )
}

fn fixture(server: bool) -> (App, Entity) {
    let mut app = App::new();
    app.set_fixed_timestep(Duration::from_millis(1))
        .set_time_update_strategy(TimeUpdateStrategy::ManualDelta(Duration::from_millis(1)))
        .add_plugins((PrismPhysicsPlugin, M15TopologyBridgePlugin))
        .add_plugins(PrismRenderPlugin::with_config(
            NullInstance::new(),
            RenderAppConfig::new(Extent3d::new_2d(8, 8)),
        ))
        .add_plugins(PrismVisibilityPlugin);
    if server {
        app.insert_resource(AssetServer::new());
    }
    app.add_plugins(PhysicsSurfacePlugin);
    app.add_plugins(M15TopologySurfacePlugin);
    let material = {
        let render = app.sub_app_mut(RenderApp).unwrap();
        let materials = render.world.resource_mut::<RenderMaterials>();
        let handle = materials.registry_mut().allocate().unwrap();
        materials
            .publish(fallback_material_record(handle, 1))
            .unwrap();
        render
            .world
            .resource_mut::<SceneRegistry>()
            .insert_material(fallback_material_record(handle, 1));
        handle
    };
    app.world_mut()
        .resource_mut::<PrismRenderScene>()
        .insert_material(fallback_material_record(material, 1));
    // Broad real frustum around the positive-world-space MPM fixture.
    app.world_mut().spawn((
        PrismCamera::new(Mat4::IDENTITY, [0, 0, 8, 8]),
        PrismFrustum(Frustum::from_planes([
            Plane::new(Vec3::X, 10.0),
            Plane::new(-Vec3::X, 10.0),
            Plane::new(Vec3::Y, 10.0),
            Plane::new(-Vec3::Y, 10.0),
            Plane::new(Vec3::Z, 10.0),
            Plane::new(-Vec3::Z, 10.0),
        ])),
        GlobalTransform::IDENTITY,
    ));
    let entity = app.world_mut().spawn((
        MpmBinding::cpu(solver()).with_surface_reconstruction(MpmSurfaceConfig {
            radius: 0.2,
            dx: 0.05,
            iso: 0.1,
            padding_cells: 1,
            max_field_nodes: 100_000,
            max_cells: 20_000,
            ..MpmSurfaceConfig::default()
        }),
        PhysicsSurface::new(GeometryHandle::new(1, 1), material, 5),
        // Source transforms must never be applied to reconstructed world points.
        Transform::from_xyz(100.0, 100.0, 100.0),
    ));
    (app, entity)
}

#[test]
fn m15_topology_mesh_commits_through_native_assets_scene_draw_and_retirement() {
    let (mut app, mpm_entity) = fixture(false);
    let material = app
        .world()
        .get::<PhysicsSurface>(mpm_entity)
        .expect("fixture material config")
        .material;
    app.world_mut().remove::<PhysicsSurface>(mpm_entity);
    app.world_mut().remove::<MpmBinding>(mpm_entity);

    let positions = vec![PhysicsVec3::ZERO, PhysicsVec3::X, PhysicsVec3::Y];
    let topology = TearableMesh::new(
        positions.clone(),
        positions.clone(),
        vec![1.0; positions.len()],
        vec![[0, 1, 2]],
    )
    .expect("valid topology");
    let mut body = SoftBody::new(SoftSolverConfig {
        gravity: PhysicsVec3::ZERO,
        iterations: 0,
        ..SoftSolverConfig::default()
    });
    for position in positions {
        body.spawn(position, 1.0);
    }
    body.attach_topology(topology, 0.0, 0.0)
        .expect("attach renderable topology");
    let source = app.world_mut().spawn((
        SoftBodyBinding(body),
        PhysicsSurface::new(GeometryHandle::new(2, 1), material, 6),
    ));
    app.update();

    let body = app
        .world()
        .resource::<PhysicsBindings>()
        .soft_body(source)
        .expect("soft body is managed by physics ECS");
    let published = app
        .world()
        .resource::<PhysicsSurfaceRuntime>()
        .binding(source)
        .expect("topology mesh reached the surface owner");
    assert_eq!(published.revision, 0);
    assert_eq!(published.version, 0);
    let mesh = app
        .world()
        .resource::<Assets<Mesh>>()
        .get(published.mesh)
        .expect("native Mesh asset committed");
    assert_eq!(mesh.vertex_count(), 3);
    assert_eq!(
        mesh.indices(),
        Some(&prism_mesh::Indices::Uint32(vec![0, 1, 2]))
    );
    assert_drawn(&app, source);

    assert!(app.world_mut().remove::<SoftBodyBinding>(source));
    app.update();
    assert_eq!(
        app.world()
            .resource::<prism_physics_ecs::M15TopologyBridge>()
            .consumer(body),
        None
    );
    assert_removed(&app, published);
}

fn topology_fixture(server: bool) -> (App, Entity) {
    let (mut app, source) = fixture(server);
    app.world_mut().remove::<MpmBinding>(source);
    let positions: Vec<_> = (0..3)
        .flat_map(|y| (0..3).map(move |x| PhysicsVec3::new(x as f32, y as f32, 0.0)))
        .collect();
    let topology = TearableMesh::new(
        positions.clone(),
        positions.clone(),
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
    .unwrap();
    let mut body = SoftBody::new(SoftSolverConfig {
        gravity: PhysicsVec3::ZERO,
        damping: 0.0,
        substeps: 1,
        iterations: 0,
        ..SoftSolverConfig::default()
    });
    for position in positions {
        body.spawn(position, 1.0);
    }
    body.attach_topology(topology, 0.0, 0.0).unwrap();
    body.topology_config.break_stress = f32::MAX;
    app.world_mut().insert(source, (SoftBodyBinding(body),));
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .config
        .default_substeps = 1;
    (app, source)
}

#[test]
fn m15_real_tear_replaces_native_indices_and_keeps_render_identity() {
    for server in [false, true] {
        let (mut app, source) = topology_fixture(server);
        app.update();
        let initial = binding(&app, source);
        let initial_revision = native_revision(&app, initial.geometry);
        let handle = app
            .world()
            .resource::<PhysicsBindings>()
            .soft_body(source)
            .unwrap();
        {
            let physics = app.world_mut().resource_mut::<PhysicsWorldResource>();
            let body = physics.soft_bodies.get_mut(handle).unwrap();
            body.topology_config = TopologyTearingConfig {
                break_stress: 0.1,
                max_front_steps: 1,
                ..TopologyTearingConfig::default()
            };
            body.particles.set_position(
                ParticleHandle::from_index(3),
                PhysicsVec3::new(3.0, 0.0, 3.0),
            );
        }
        app.update();
        let torn = binding(&app, source);
        assert_eq!(torn.mesh, initial.mesh);
        assert_eq!(torn.proxy, initial.proxy);
        assert_eq!(torn.epoch, initial.epoch);
        assert_eq!(torn.version, 1);
        assert_eq!(torn.revision, 1);
        assert_eq!(native_revision(&app, torn.geometry), initial_revision + 1);
        let state = app
            .world()
            .resource::<prism_physics_ecs::M15TopologyBridge>()
            .consumer(handle)
            .unwrap();
        assert!(!state.last_events().is_empty());
        let mesh = app
            .world()
            .resource::<Assets<Mesh>>()
            .get(torn.mesh)
            .unwrap();
        assert!(mesh.vertex_count() > 9);
        assert_eq!(mesh.vertex_count(), state.render().vertices.len());
        assert_eq!(
            mesh.indices(),
            Some(&prism_mesh::Indices::Uint32(
                state.render().triangles.iter().flatten().copied().collect(),
            ))
        );
        assert_drawn(&app, source);
        freeze(&mut app);
        app.update();
        assert_eq!(native_revision(&app, torn.geometry), initial_revision + 1);
        assert_drawn(&app, source);
    }
}

#[test]
fn m15_late_configuration_and_reenable_publish_without_another_physics_tick() {
    for initially_missing in [false, true] {
        let (mut app, source) = topology_fixture(false);
        let config = *app.world().get::<PhysicsSurface>(source).unwrap();
        if initially_missing {
            app.world_mut().remove::<PhysicsSurface>(source);
        } else {
            app.world_mut()
                .get_mut::<PhysicsSurface>(source)
                .unwrap()
                .enabled = false;
        }
        app.update();
        assert!(app
            .world()
            .resource::<PhysicsSurfaceRuntime>()
            .binding(source)
            .is_none());
        freeze(&mut app);
        app.world_mut().insert(source, (config,));
        app.update();
        assert_drawn(&app, source);
        let old = binding(&app, source);
        let revision = native_revision(&app, old.geometry);
        app.world_mut()
            .get_mut::<PhysicsSurface>(source)
            .unwrap()
            .enabled = false;
        app.update();
        assert_removed(&app, old);
        app.world_mut()
            .get_mut::<PhysicsSurface>(source)
            .unwrap()
            .enabled = true;
        app.update();
        assert_eq!(binding(&app, source).version, old.version);
        assert!(native_revision(&app, old.geometry) > revision);
        assert_drawn(&app, source);
    }
}

#[test]
fn m15_authoring_replacement_and_body_retirement_do_not_reuse_stale_topology() {
    let (mut app, source) = topology_fixture(false);
    app.update();
    let old_body = app
        .world()
        .resource::<PhysicsBindings>()
        .soft_body(source)
        .unwrap();
    let old_binding = binding(&app, source);
    let old_revision = native_revision(&app, old_binding.geometry);
    app.world_mut()
        .get_mut::<SoftBodyBinding>(source)
        .unwrap()
        .0
        .config
        .gravity = PhysicsVec3::new(0.0, -1.0, 0.0);
    app.update();
    let new_body = app
        .world()
        .resource::<PhysicsBindings>()
        .soft_body(source)
        .unwrap();
    assert_ne!(new_body, old_body);
    let bridge = app
        .world()
        .resource::<prism_physics_ecs::M15TopologyBridge>();
    assert!(bridge.consumer(old_body).is_none());
    assert!(bridge.consumer(new_body).is_some());
    assert_eq!(binding(&app, source).version, 0);
    assert!(native_revision(&app, old_binding.geometry) > old_revision);
    assert_drawn(&app, source);
    let last = binding(&app, source);
    app.world_mut().despawn(source);
    app.update();
    assert_removed(&app, last);
}

#[test]
fn m15_live_deformation_updates_positions_normals_and_bounds_without_a_tear() {
    let (mut app, source) = topology_fixture(false);
    app.update();
    let old = binding(&app, source);
    let revision = native_revision(&app, old.geometry);
    let handle = app
        .world()
        .resource::<PhysicsBindings>()
        .soft_body(source)
        .unwrap();
    app.world_mut()
        .resource_mut::<PhysicsWorldResource>()
        .soft_bodies
        .get_mut(handle)
        .unwrap()
        .particles
        .set_position(
            ParticleHandle::from_index(4),
            PhysicsVec3::new(1.0, 1.0, 2.0),
        );
    app.update();
    let next = binding(&app, source);
    assert_eq!(next.version, 0, "deformation is not a topology edit");
    assert_eq!(next.revision, old.revision + 1);
    assert_eq!(next.mesh, old.mesh);
    assert_eq!(next.proxy, old.proxy);
    assert_eq!(native_revision(&app, next.geometry), revision + 1);
    let mesh = app
        .world()
        .resource::<Assets<Mesh>>()
        .get(next.mesh)
        .unwrap();
    let Some((_, VertexAttributeValues::Float32x3(positions))) = mesh.attribute(0) else {
        panic!("position attribute");
    };
    assert_eq!(positions[4], [1.0, 1.0, 2.0]);
    let Some((_, VertexAttributeValues::Float32x3(normals))) = mesh.attribute(1) else {
        panic!("normal attribute");
    };
    assert!(normals.iter().any(|n| n[0].abs() > 0.1 || n[1].abs() > 0.1));
    let bounds = app.world().get::<LocalBounds>(next.proxy).unwrap();
    assert!(bounds.0.max.z >= 2.0);
    assert_drawn(&app, source);
    freeze(&mut app);
    app.update();
    assert_eq!(native_revision(&app, next.geometry), revision + 1);
}

#[test]
fn m15_invalid_live_deformation_retires_and_recovers_without_a_physics_tick() {
    let (mut app, source) = topology_fixture(false);
    app.update();
    freeze(&mut app);
    let original = binding(&app, source);
    let original_revision = native_revision(&app, original.geometry);
    let handle = app
        .world()
        .resource::<PhysicsBindings>()
        .soft_body(source)
        .unwrap();
    let point = ParticleHandle::from_index(4);
    let accepted = app
        .world()
        .resource::<PhysicsWorldResource>()
        .soft_bodies
        .get(handle)
        .unwrap()
        .particles
        .position(point)
        .unwrap();

    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let previous = binding(&app, source);
        app.world_mut()
            .resource_mut::<PhysicsWorldResource>()
            .soft_bodies
            .get_mut(handle)
            .unwrap()
            .particles
            .set_position(point, PhysicsVec3::new(invalid, 1.0, 0.0));
        let rejected = app.world().resource::<PhysicsSurfaceRuntime>().rejected;
        app.update();
        assert_removed(&app, previous);
        assert_eq!(
            app.world().resource::<PhysicsSurfaceRuntime>().rejected,
            rejected + 1
        );

        // Returning exactly to the cached positions must still republish after
        // retirement, without requiring a new tear or a successful solver tick.
        app.world_mut()
            .resource_mut::<PhysicsWorldResource>()
            .soft_bodies
            .get_mut(handle)
            .unwrap()
            .particles
            .set_position(point, accepted);
        app.update();
        let recovered = binding(&app, source);
        assert_eq!(recovered.geometry, original.geometry);
        assert_eq!(recovered.version, original.version);
        assert_eq!(recovered.revision, original.revision);
        assert_ne!(recovered.proxy, previous.proxy);
        assert_ne!(recovered.mesh, previous.mesh);
        assert!(native_revision(&app, recovered.geometry) > original_revision);
        assert_drawn(&app, source);
        let revision = native_revision(&app, recovered.geometry);
        app.update();
        assert_eq!(binding(&app, source), recovered);
        assert_eq!(native_revision(&app, recovered.geometry), revision);
    }
}

fn binding(app: &App, entity: Entity) -> PhysicsSurfaceBinding {
    app.world()
        .resource::<PhysicsSurfaceRuntime>()
        .binding(entity)
        .unwrap()
}

fn native_revision(app: &App, geometry: GeometryHandle) -> u32 {
    app.get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<SceneRegistry>()
        .geometry(geometry)
        .unwrap()
        .revision
}

fn freeze(app: &mut App) {
    app.set_time_update_strategy(TimeUpdateStrategy::ManualDelta(Duration::ZERO));
}

fn draw_totals(app: &App) -> (u64, u64) {
    let stats = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<RenderFrameStats>();
    (stats.draws_queued, stats.draws_recorded)
}

fn assert_drawn(app: &App, entity: Entity) {
    let binding = binding(app, entity);
    let render = app.get_sub_app(RenderApp).unwrap();
    let registry = render.world.resource::<SceneRegistry>();
    assert_eq!(registry.geometry_mesh(binding.geometry), Some(binding.mesh));
    let mesh = render
        .world
        .resource::<RenderAssets<RenderMesh>>()
        .get(binding.mesh)
        .expect("normal RenderMesh prepare allocated GPU buffers");
    assert!(mesh.vertex_count > 0);
    assert!(mesh.element_count() > 0);
    assert!(!mesh.buffers.vertices.is_empty());
    assert!(mesh.buffers.indices.is_some());
    for location in [0, 1] {
        assert!(mesh
            .layout
            .iter()
            .flat_map(|stream| &stream.attributes)
            .any(|attribute| {
                attribute.shader_location == location
                    && attribute.format == prism_render_driver::VertexFormat::Float32x3
            }));
    }
    assert!(registry
        .mesh_class(
            app.world()
                .get::<PhysicsSurface>(entity)
                .unwrap()
                .vertex_buffer_class
        )
        .is_some());
    assert!(render
        .world
        .resource::<NativeSceneGpuState>()
        .instance_buffer()
        .is_some());
    assert!(render
        .world
        .resource::<NativeGeometryGpuState>()
        .header_buffer()
        .is_some());
    let scene = app.world().resource::<PrismRenderScene>();
    let scene_handle = scene.handle_for(binding.proxy).unwrap();
    assert_eq!(
        scene.instance_count(),
        app.world().resource::<PhysicsSurfaceRuntime>().live_count()
    );
    let views = render
        .world
        .resource::<prism_render_app::ExtractedVisibilityViews>();
    assert_eq!(views.len(), 1);
    assert!(views
        .iter()
        .next()
        .unwrap()
        .work
        .iter()
        .any(|work| work.geometry == binding.geometry && work.scene == scene_handle));
    let stats = render.world.resource::<RenderFrameStats>();
    assert!(stats.draws_queued > 0);
    assert!(stats.draws_recorded > 0);
    assert_eq!(
        app.world().get::<GlobalTransform>(binding.proxy),
        Some(&GlobalTransform::IDENTITY)
    );
}

fn assert_removed(app: &App, old: PhysicsSurfaceBinding) {
    assert!(app.world().get_entity(old.proxy).is_err());
    assert_eq!(
        app.world().resource::<PhysicsSurfaceRuntime>().live_count(),
        0
    );
    assert_eq!(
        app.world().resource::<PrismRenderScene>().instance_count(),
        0
    );
    assert!(app
        .world()
        .resource::<PrismRenderScene>()
        .geometry_records()
        .next()
        .is_none());
    let render = app.get_sub_app(RenderApp).unwrap();
    let registry = render.world.resource::<SceneRegistry>();
    assert!(registry.geometry(old.geometry).is_none());
    assert!(registry.geometry_mesh(old.geometry).is_none());
    assert!(render
        .world
        .resource::<RenderAssets<RenderMesh>>()
        .get(old.mesh)
        .is_none());
    assert!(render
        .world
        .resource::<prism_render_app::ExtractedVisibilityViews>()
        .iter()
        .all(|view| view.work.is_empty()));
    assert_eq!(
        render
            .world
            .resource::<AssetSyncStats<RenderMesh>>()
            .last
            .released,
        1
    );
}

#[test]
fn fixed_step_surface_reaches_native_buffers_and_recorded_draw_and_unloads() {
    for server in [false, true] {
        let (mut app, entity) = fixture(server);
        app.update();
        assert_drawn(&app, entity);
        let first = binding(&app, entity);
        assert_eq!(first.version, 1);
        let source = app.world().get::<MpmSurfaceSnapshot>(entity).unwrap();
        assert_eq!(first.revision, source.revision);
        if !server {
            let mesh = app
                .world()
                .resource::<Assets<Mesh>>()
                .get(first.mesh)
                .unwrap();
            assert!(matches!(
                mesh.attribute(0),
                Some((_, VertexAttributeValues::Float32x3(_)))
            ));
            assert!(matches!(
                mesh.attribute(1),
                Some((_, VertexAttributeValues::Float32x3(_)))
            ));
        } else {
            assert!(app
                .world()
                .resource::<AssetServer>()
                .with_asset::<Mesh, _>(first.mesh, |mesh| mesh.validate().is_ok())
                .unwrap());
        }
        // A real subsequent fixed step republishes into the same asset/proxy.
        app.update();
        let updated = binding(&app, entity);
        assert_eq!(updated.mesh, first.mesh);
        assert_eq!(updated.proxy, first.proxy);
        assert!(updated.revision > first.revision);
        assert_drawn(&app, entity);
        freeze(&mut app);
        app.world_mut().despawn(entity);
        app.update();
        assert_removed(&app, updated);
    }
}

#[test]
fn unchanged_revision_has_no_mesh_events_or_prepare_but_keeps_drawing() {
    let (mut app, entity) = fixture(false);
    app.update();
    freeze(&mut app);
    let before = binding(&app, entity);
    let publications = app.world().resource::<PhysicsSurfaceRuntime>().publications;
    let sync_before = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<AssetSyncStats<RenderMesh>>()
        .last;
    let snapshot = app
        .world()
        .get::<MpmSurfaceSnapshot>(entity)
        .unwrap()
        .mesh
        .clone();
    for _ in 0..3 {
        app.update();
        assert_eq!(binding(&app, entity), before);
        assert_eq!(
            app.world().resource::<PhysicsSurfaceRuntime>().publications,
            publications
        );
        assert_eq!(
            app.get_sub_app(RenderApp)
                .unwrap()
                .world
                .resource::<AssetSyncStats<RenderMesh>>()
                .last,
            sync_before
        );
        assert!(Arc::ptr_eq(
            &snapshot,
            &app.world().get::<MpmSurfaceSnapshot>(entity).unwrap().mesh
        ));
        assert_drawn(&app, entity);
    }
    app.world_mut()
        .get_mut::<PhysicsSurface>(entity)
        .unwrap()
        .render_layers = 0;
    let draws_before = draw_totals(&app);
    app.update();
    assert_eq!(binding(&app, entity).mesh, before.mesh);
    assert_eq!(
        app.world().resource::<PhysicsSurfaceRuntime>().publications,
        publications
    );
    assert_eq!(draw_totals(&app), draws_before);
    assert!(app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<prism_render_app::ExtractedVisibilityViews>()
        .iter()
        .all(|view| view.work.is_empty()));
}

#[test]
fn same_particle_version_new_surface_revision_and_reset_epoch_reprepare() {
    let (mut app, entity) = fixture(false);
    app.update();
    freeze(&mut app);
    let first = binding(&app, entity);
    let first_native_revision = native_revision(&app, first.geometry);
    let mut changed = app
        .world()
        .get::<MpmSurfaceSnapshot>(entity)
        .unwrap()
        .clone();
    changed.revision += 1;
    Arc::make_mut(&mut changed.mesh)
        .positions
        .iter_mut()
        .for_each(|p| p.x += 0.2);
    let changed_min = changed
        .mesh
        .positions
        .iter()
        .map(|p| p.x)
        .fold(f32::INFINITY, f32::min);
    app.world_mut().insert(entity, (changed,));
    app.update();
    let second = binding(&app, entity);
    assert_eq!(second.version, first.version);
    assert!(second.revision > first.revision);
    assert_eq!(second.mesh, first.mesh);
    let second_native_revision = native_revision(&app, second.geometry);
    assert_eq!(second_native_revision, first_native_revision + 1);
    let render = app.get_sub_app(RenderApp).unwrap();
    assert_eq!(
        render
            .world
            .resource::<AssetSyncStats<RenderMesh>>()
            .last
            .prepared,
        1
    );
    assert_eq!(
        render
            .world
            .resource::<RenderAssets<RenderMesh>>()
            .get(second.mesh)
            .unwrap()
            .bounds
            .unwrap()
            .min[0],
        changed_min
    );
    assert_drawn(&app, entity);
    let mut rebuilt = app
        .world()
        .get::<MpmSurfaceSnapshot>(entity)
        .unwrap()
        .clone();
    rebuilt.epoch += 1;
    rebuilt.revision = 1;
    rebuilt.version = 1;
    app.world_mut().insert(entity, (rebuilt,));
    app.update();
    assert!(binding(&app, entity).epoch > first.epoch);
    assert_eq!(binding(&app, entity).revision, 1);
    assert_eq!(
        native_revision(&app, second.geometry),
        second_native_revision + 1
    );
    assert_eq!(
        app.get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<AssetSyncStats<RenderMesh>>()
            .last
            .prepared,
        1
    );
    assert_drawn(&app, entity);
}

#[test]
fn failed_step_config_rebuild_and_runtime_reset_reach_native_renderer() {
    let (mut app, entity) = fixture(false);
    app.update();
    let first = binding(&app, entity);
    let tick = app.world().get::<MpmSurfaceSnapshot>(entity).unwrap().tick;
    let surface_config = app
        .world()
        .get::<MpmBinding>(entity)
        .unwrap()
        .surface
        .unwrap();
    app.set_fixed_timestep(Duration::from_millis(2))
        .set_time_update_strategy(TimeUpdateStrategy::ManualDelta(Duration::from_millis(2)));
    app.world_mut()
        .get_mut::<MpmBinding>(entity)
        .unwrap()
        .surface
        .as_mut()
        .unwrap()
        .radius = 0.15;
    app.update();
    let rebuilt = binding(&app, entity);
    assert_eq!(rebuilt.epoch, first.epoch);
    assert_eq!(rebuilt.version, first.version);
    assert!(rebuilt.revision > first.revision);
    assert_eq!(
        app.world().get::<MpmSurfaceSnapshot>(entity).unwrap().tick,
        tick
    );
    assert_eq!(rebuilt.mesh, first.mesh);
    assert_eq!(
        app.get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<AssetSyncStats<RenderMesh>>()
            .last
            .prepared,
        1
    );
    assert_drawn(&app, entity);
    app.world_mut()
        .get_mut::<MpmBinding>(entity)
        .unwrap()
        .surface = None;
    app.update();
    assert_removed(&app, rebuilt);

    // Re-enable against the last particles even while stepping is rejected.
    app.world_mut()
        .get_mut::<MpmBinding>(entity)
        .unwrap()
        .surface = Some(surface_config);
    app.update();
    assert_drawn(&app, entity);
    let enabled = binding(&app, entity);
    let enabled_native_revision = native_revision(&app, enabled.geometry);
    app.world_mut()
        .get_mut::<MpmBinding>(entity)
        .unwrap()
        .surface
        .as_mut()
        .unwrap()
        .dx = f32::NAN;
    app.update();
    assert_removed(&app, enabled);

    app.world_mut()
        .get_mut::<MpmBinding>(entity)
        .unwrap()
        .surface = Some(surface_config);
    app.set_fixed_timestep(Duration::from_millis(1))
        .set_time_update_strategy(TimeUpdateStrategy::ManualDelta(Duration::from_millis(1)));
    app.world_mut()
        .resource_mut::<MpmRuntimeResource>()
        .remove(entity);
    app.update();
    assert!(binding(&app, entity).epoch > first.epoch);
    assert_eq!(binding(&app, entity).version, 1);
    assert_eq!(
        native_revision(&app, enabled.geometry),
        enabled_native_revision + 1
    );
    assert_drawn(&app, entity);
}

#[test]
fn render_world_conflict_retries_unchanged_publication_without_repreparing_mesh() {
    for server in [false, true] {
        for generation in [1, 2] {
            let (mut app, entity) = fixture(server);
            let config = *app.world().get::<PhysicsSurface>(entity).unwrap();
            // This producer exists only in the render world, so main-world
            // reservation checks cannot see it. Cover identical and distinct
            // generations at the same GPU geometry index.
            let external = GeometryRecord {
                handle: GeometryHandle::new(config.geometry.index, generation),
                revision: 17,
                vertex_buffer_class: 99,
                ..Default::default()
            };
            app.sub_app_mut(RenderApp)
                .unwrap()
                .world
                .resource_mut::<SceneRegistry>()
                .insert_geometry(external.clone());
            app.update();
            freeze(&mut app);
            let published = binding(&app, entity);
            let publications = app.world().resource::<PhysicsSurfaceRuntime>().publications;
            let snapshot = app
                .world()
                .get::<MpmSurfaceSnapshot>(entity)
                .unwrap()
                .clone();
            let registry_epoch = app
                .get_sub_app(RenderApp)
                .unwrap()
                .world
                .resource::<SceneRegistry>()
                .geometry_epoch();
            let published_scene = app
                .world()
                .resource::<PrismRenderScene>()
                .handle_for(published.proxy)
                .unwrap();
            let draws_before = draw_totals(&app);
            let sync_before = app
                .get_sub_app(RenderApp)
                .unwrap()
                .world
                .resource::<AssetSyncStats<RenderMesh>>()
                .last;
            for _ in 0..3 {
                app.update();
                assert_eq!(binding(&app, entity), published);
                assert_eq!(
                    app.world().resource::<PhysicsSurfaceRuntime>().publications,
                    publications
                );
                assert_eq!(*app.world().get::<PhysicsSurface>(entity).unwrap(), config);
                let current = app.world().get::<MpmSurfaceSnapshot>(entity).unwrap();
                assert_eq!(
                    (current.epoch, current.revision),
                    (snapshot.epoch, snapshot.revision)
                );
                assert!(Arc::ptr_eq(&current.mesh, &snapshot.mesh));
                let render = app.get_sub_app(RenderApp).unwrap();
                let registry = render.world.resource::<SceneRegistry>();
                assert_eq!(registry.geometry(external.handle), Some(&external));
                assert_eq!(registry.geometry_mesh(external.handle), None);
                assert_eq!(registry.geometry_epoch(), registry_epoch);
                assert!(render
                    .world
                    .resource::<prism_render_app::ExtractedVisibilityViews>()
                    .iter()
                    .any(|view| view.work.iter().any(|work| work.scene == published_scene)));
                assert_eq!(draw_totals(&app), draws_before);
                assert_eq!(
                    render.world.resource::<AssetSyncStats<RenderMesh>>().last,
                    sync_before
                );
                assert!(render
                    .world
                    .resource::<RenderAssets<RenderMesh>>()
                    .get(published.mesh)
                    .is_some());
            }
            app.sub_app_mut(RenderApp)
                .unwrap()
                .world
                .resource_mut::<SceneRegistry>()
                .remove_geometry(external.handle);
            // No new snapshot, config edit, asset write or native revision is
            // needed to register the publication that was blocked earlier.
            app.update();
            assert_eq!(binding(&app, entity), published);
            assert_eq!(native_revision(&app, published.geometry), 1);
            assert_eq!(
                app.world().resource::<PhysicsSurfaceRuntime>().publications,
                publications
            );
            assert_eq!(
                app.get_sub_app(RenderApp)
                    .unwrap()
                    .world
                    .resource::<AssetSyncStats<RenderMesh>>()
                    .last,
                sync_before
            );
            assert_drawn(&app, entity);
        }
    }
}

#[test]
fn render_world_takeover_retracts_surface_work_and_recovers_existing_revision() {
    for server in [false, true] {
        let (mut app, entity) = fixture(server);
        app.update();
        freeze(&mut app);
        let published = binding(&app, entity);
        let publications = app.world().resource::<PhysicsSurfaceRuntime>().publications;
        let record = app
            .get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<SceneRegistry>()
            .geometry(published.geometry)
            .unwrap()
            .clone();
        let external = GeometryRecord {
            handle: GeometryHandle::new(
                published.geometry.index,
                published.geometry.generation + 1,
            ),
            revision: 29,
            vertex_buffer_class: 99,
            ..Default::default()
        };
        let registry = app
            .sub_app_mut(RenderApp)
            .unwrap()
            .world
            .resource_mut::<SceneRegistry>();
        registry.remove_geometry(published.geometry);
        registry.insert_geometry(external.clone());
        // Leave the previous bridge mesh binding behind deliberately. It must
        // not make ownership of a different generation look like our own.
        let registry_epoch = registry.geometry_epoch();
        let published_scene = app
            .world()
            .resource::<PrismRenderScene>()
            .handle_for(published.proxy)
            .unwrap();
        let draws_before = draw_totals(&app);
        let sync_before = app
            .get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<AssetSyncStats<RenderMesh>>()
            .last;
        for _ in 0..3 {
            app.update();
            assert_eq!(binding(&app, entity), published);
            let render = app.get_sub_app(RenderApp).unwrap();
            let registry = render.world.resource::<SceneRegistry>();
            assert_eq!(registry.geometry(external.handle), Some(&external));
            assert_eq!(registry.geometry(published.geometry), None);
            assert_eq!(registry.geometry_mesh(external.handle), None);
            assert_eq!(registry.geometry_epoch(), registry_epoch);
            assert!(render
                .world
                .resource::<prism_render_app::ExtractedVisibilityViews>()
                .iter()
                .any(|view| view.work.iter().any(|work| work.scene == published_scene)));
            assert_eq!(draw_totals(&app), draws_before);
            assert_eq!(
                render.world.resource::<AssetSyncStats<RenderMesh>>().last,
                sync_before
            );
        }
        app.sub_app_mut(RenderApp)
            .unwrap()
            .world
            .resource_mut::<SceneRegistry>()
            .remove_geometry(external.handle);
        app.update();
        assert_eq!(binding(&app, entity), published);
        assert_eq!(
            app.world().resource::<PhysicsSurfaceRuntime>().publications,
            publications
        );
        assert_eq!(
            app.get_sub_app(RenderApp)
                .unwrap()
                .world
                .resource::<SceneRegistry>()
                .geometry(published.geometry),
            Some(&record)
        );
        assert_eq!(
            app.get_sub_app(RenderApp)
                .unwrap()
                .world
                .resource::<AssetSyncStats<RenderMesh>>()
                .last,
            sync_before
        );
        assert_drawn(&app, entity);
    }
}

#[test]
fn disabled_empty_invalid_and_missing_components_retire_every_native_owner() {
    for reason in 0..12 {
        let (mut app, entity) = fixture(false);
        app.update();
        freeze(&mut app);
        let old = binding(&app, entity);
        match reason {
            0 => {
                app.world_mut()
                    .get_mut::<PhysicsSurface>(entity)
                    .unwrap()
                    .enabled = false
            }
            1 | 2 | 6..=11 => {
                let mut snapshot = app
                    .world()
                    .get::<MpmSurfaceSnapshot>(entity)
                    .unwrap()
                    .clone();
                snapshot.revision += 1;
                let mesh = Arc::make_mut(&mut snapshot.mesh);
                match reason {
                    1 => mesh.indices.clear(),
                    2 => mesh.positions[0].x = f32::NAN,
                    6 => mesh.normals[0].x = f32::NAN,
                    7 => mesh.normals[0] = PhysicsVec3::ZERO,
                    8 => mesh.normals[0] = PhysicsVec3::splat(f32::MAX),
                    9 => {
                        mesh.normals.pop();
                    }
                    10 => mesh.indices[0] = u32::MAX,
                    _ => {
                        mesh.positions[0] = PhysicsVec3::splat(f32::MAX);
                        mesh.positions[1] = PhysicsVec3::splat(-f32::MAX);
                    }
                }
                app.world_mut().insert(entity, (snapshot,));
            }
            3 => {
                app.world_mut().remove::<MpmSurfaceSnapshot>(entity);
            }
            4 => {
                app.world_mut().remove::<MpmBinding>(entity);
            }
            _ => {
                app.world_mut().remove::<PhysicsSurface>(entity);
            }
        }
        app.update();
        assert!(
            app.world().get_entity(old.proxy).is_err(),
            "retirement case {reason} kept the old proxy alive"
        );
        assert_removed(&app, old);
        app.update();
        assert_eq!(
            app.world().resource::<PhysicsSurfaceRuntime>().live_count(),
            0
        );
    }
}

#[test]
fn multiple_or_missing_views_suppress_only_surface_work_and_recover() {
    let (mut app, entity) = fixture(false);
    app.update();
    assert_drawn(&app, entity);
    freeze(&mut app);
    let original = binding(&app, entity);
    let (camera, frustum, pose) = {
        let mut query = app
            .world_mut()
            .query::<(&PrismCamera, &PrismFrustum, &GlobalTransform)>();
        let (camera, frustum, pose) = query.iter(app.world()).next().unwrap();
        (*camera, *frustum, *pose)
    };
    let second = app.world_mut().spawn((camera, frustum, pose));
    let draws_before = draw_totals(&app);
    app.update();
    assert_eq!(binding(&app, entity), original);
    assert_eq!(draw_totals(&app), draws_before);
    assert_eq!(
        app.get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<prism_render_app::ExtractedVisibilityViews>()
            .len(),
        2
    );
    app.world_mut().despawn(second);
    app.update();
    assert_drawn(&app, entity);
    let cameras: Vec<_> = {
        let mut query = app.world_mut().query::<(Entity, &PrismCamera)>();
        query.iter(app.world()).map(|(entity, _)| entity).collect()
    };
    for camera in cameras {
        app.world_mut().despawn(camera);
    }
    let draws_before = draw_totals(&app);
    app.update();
    assert_eq!(binding(&app, entity), original);
    assert_eq!(draw_totals(&app), draws_before);
    assert!(app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<prism_render_app::ExtractedVisibilityViews>()
        .is_empty());
}

#[test]
fn entity_reuse_and_geometry_change_do_not_retain_old_instances_or_bindings() {
    let (mut app, entity) = fixture(false);
    app.update();
    let old = binding(&app, entity);
    let authored = app.world().get::<MpmBinding>(entity).unwrap().clone();
    let mut config = *app.world().get::<PhysicsSurface>(entity).unwrap();
    app.world_mut().despawn(entity);
    let replacement = app.world_mut().spawn((authored, config));
    assert_ne!(entity, replacement);
    app.update();
    assert!(app
        .world()
        .resource::<PhysicsSurfaceRuntime>()
        .binding(entity)
        .is_none());
    let next = binding(&app, replacement);
    assert_ne!(next.mesh, old.mesh);
    assert_ne!(next.proxy, old.proxy);
    assert_drawn(&app, replacement);
    freeze(&mut app);
    config.geometry = GeometryHandle::new(2, 1);
    app.world_mut().insert(replacement, (config,));
    app.update();
    assert_drawn(&app, replacement);
    let registry = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<SceneRegistry>();
    assert!(registry.geometry(old.geometry).is_none());
    assert!(registry.geometry_mesh(old.geometry).is_none());
    assert_eq!(registry.bound_geometry_count(), 1);
}

#[test]
fn geometry_round_trip_preserves_each_native_revision_history() {
    let (mut app, entity) = fixture(false);
    app.update();
    freeze(&mut app);
    let first = binding(&app, entity).geometry;
    let second = GeometryHandle::new(2, 1);
    for (geometry, revision) in [(second, 1), (first, 2), (second, 2), (first, 3)] {
        let old = binding(&app, entity);
        app.world_mut()
            .get_mut::<PhysicsSurface>(entity)
            .unwrap()
            .geometry = geometry;
        app.update();
        let current = binding(&app, entity);
        assert_eq!(current.geometry, geometry);
        assert_ne!(current.mesh, old.mesh);
        assert_ne!(current.proxy, old.proxy);
        let registry = app
            .get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<SceneRegistry>();
        assert_eq!(registry.geometry(geometry).unwrap().revision, revision);
        assert!(registry.geometry(old.geometry).is_none());
        assert!(registry.geometry_mesh(old.geometry).is_none());
        assert_eq!(registry.bound_geometry_count(), 1);
        assert_drawn(&app, entity);
    }
}

#[test]
fn failed_asset_write_retries_without_resetting_native_geometry_revision() {
    let (mut app, entity) = fixture(false);
    app.update();
    freeze(&mut app);
    let old = binding(&app, entity);
    let old_revision = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<SceneRegistry>()
        .geometry(old.geometry)
        .unwrap()
        .revision;
    // Make the bridge's old strong handle stale, then request a real re-upload.
    // This is the compatibility arena's concrete fulfill(false) failure path.
    app.world_mut()
        .resource_mut::<Assets<Mesh>>()
        .remove(old.mesh);
    app.world_mut()
        .get_mut::<MpmSurfaceSnapshot>(entity)
        .unwrap()
        .revision += 1;
    app.update();
    assert_removed(&app, old);
    app.update();
    let recovered = binding(&app, entity);
    assert_ne!(recovered.mesh, old.mesh);
    assert_ne!(recovered.proxy, old.proxy);
    assert_eq!(
        app.get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<SceneRegistry>()
            .geometry(recovered.geometry)
            .unwrap()
            .revision,
        old_revision + 1
    );
    assert_drawn(&app, entity);
}

#[test]
fn retired_sources_reusing_same_geometry_keep_native_revision_monotonic() {
    for server in [false, true] {
        for reason in 0..6 {
            let (mut app, entity) = fixture(server);
            app.update();
            app.update();
            freeze(&mut app);
            let first = binding(&app, entity);
            let authored = app.world().get::<MpmBinding>(entity).unwrap().clone();
            let config = *app.world().get::<PhysicsSurface>(entity).unwrap();
            let snapshot = app
                .world()
                .get::<MpmSurfaceSnapshot>(entity)
                .unwrap()
                .clone();
            let first_native_revision = app
                .get_sub_app(RenderApp)
                .unwrap()
                .world
                .resource::<SceneRegistry>()
                .geometry(first.geometry)
                .unwrap()
                .revision;
            assert!(first_native_revision > 1);
            match reason {
                0 => {
                    app.world_mut()
                        .get_mut::<PhysicsSurface>(entity)
                        .unwrap()
                        .enabled = false
                }
                1 => {
                    app.world_mut().remove::<PhysicsSurface>(entity);
                }
                2 => {
                    app.world_mut()
                        .get_mut::<MpmBinding>(entity)
                        .unwrap()
                        .surface = None
                }
                3 => {
                    app.world_mut().remove::<MpmBinding>(entity);
                }
                4 => {
                    app.world_mut().remove::<MpmSurfaceSnapshot>(entity);
                }
                _ => {
                    app.world_mut().despawn(entity);
                }
            }
            app.update();
            assert_removed(&app, first);
            // Restore exactly the same snapshot, or hand its reservation to a
            // different full entity identity. Neither may restart at revision 1.
            let source = if reason == 5 {
                app.world_mut().spawn((authored, config, snapshot))
            } else {
                app.world_mut().insert(entity, (authored, config, snapshot));
                entity
            };
            app.update();
            let second = binding(&app, source);
            assert_eq!(second.geometry, first.geometry);
            assert_eq!(
                (second.epoch, second.revision),
                (first.epoch, first.revision)
            );
            assert_ne!(second.mesh, first.mesh);
            assert_ne!(second.proxy, first.proxy);
            let second_native_revision = app
                .get_sub_app(RenderApp)
                .unwrap()
                .world
                .resource::<SceneRegistry>()
                .geometry(second.geometry)
                .unwrap()
                .revision;
            assert_eq!(second_native_revision, first_native_revision + 1);
            assert_drawn(&app, source);
        }
    }
}

#[test]
fn shared_class_survives_one_surface_removal_and_class_change_cleans_only_orphans() {
    let (mut app, entity) = fixture(false);
    app.update();
    let first = binding(&app, entity);
    let authored = app.world().get::<MpmBinding>(entity).unwrap().clone();
    let mut config = *app.world().get::<PhysicsSurface>(entity).unwrap();
    config.geometry = GeometryHandle::new(2, 1);
    let second = app.world_mut().spawn((authored, config));
    app.update();
    assert_drawn(&app, entity);
    assert_drawn(&app, second);
    freeze(&mut app);
    app.world_mut().despawn(entity);
    app.update();
    assert_drawn(&app, second);
    {
        let render = app.get_sub_app(RenderApp).unwrap();
        let registry = render.world.resource::<SceneRegistry>();
        assert!(registry.geometry(first.geometry).is_none());
        assert!(registry.geometry_mesh(first.geometry).is_none());
        assert_eq!(registry.bound_geometry_count(), 1);
        assert!(registry.mesh_class(5).is_some());
    }
    app.world_mut()
        .get_mut::<PhysicsSurface>(second)
        .unwrap()
        .vertex_buffer_class = 6;
    app.update();
    assert_drawn(&app, second);
    let registry = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<SceneRegistry>();
    assert!(registry.mesh_class(5).is_none());
    assert!(registry.mesh_class(6).is_some());
    let last = binding(&app, second);
    app.world_mut().despawn(second);
    app.update();
    assert_removed(&app, last);
    assert!(app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<SceneRegistry>()
        .mesh_class(6)
        .is_none());
}

#[test]
fn multiple_views_retract_owned_work_without_erasing_another_native_producer() {
    let (mut app, entity) = fixture(false);
    app.update();
    freeze(&mut app);
    let owned = binding(&app, entity);
    let bounds = *app.world().get::<LocalBounds>(owned.proxy).unwrap();
    let material = app.world().get::<PhysicsSurface>(entity).unwrap().material;
    // A genuine native instance, deliberately not owned by this bridge.
    let other = app.world_mut().spawn((
        PrismRenderable::new(owned.geometry, material),
        bounds,
        GlobalTransform::IDENTITY,
    ));
    app.update();
    let other_scene = app
        .world()
        .resource::<PrismRenderScene>()
        .handle_for(other)
        .unwrap();
    let owned_scene = app
        .world()
        .resource::<PrismRenderScene>()
        .handle_for(owned.proxy)
        .unwrap();
    let initial_views = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<prism_render_app::ExtractedVisibilityViews>();
    assert_eq!(initial_views.len(), 1);
    assert!(initial_views
        .iter()
        .next()
        .unwrap()
        .work
        .iter()
        .any(|item| item.scene == other_scene));
    assert!(initial_views
        .iter()
        .next()
        .unwrap()
        .work
        .iter()
        .any(|item| item.scene == owned_scene));
    let (camera, frustum, pose) = {
        let mut query = app
            .world_mut()
            .query::<(&PrismCamera, &PrismFrustum, &GlobalTransform)>();
        let (camera, frustum, pose) = query.iter(app.world()).next().unwrap();
        (*camera, *frustum, *pose)
    };
    let second_camera = app.world_mut().spawn((camera, frustum, pose));
    let draws_before = draw_totals(&app);
    app.update();
    assert_eq!(binding(&app, entity), owned);
    let render = app.get_sub_app(RenderApp).unwrap();
    let views = render
        .world
        .resource::<prism_render_app::ExtractedVisibilityViews>();
    assert_eq!(views.len(), 2);
    for view in views.iter() {
        assert!(view.work.iter().any(|item| item.scene == other_scene));
        assert!(view.work.iter().any(|item| item.scene == owned_scene));
    }
    assert_eq!(draw_totals(&app), (draws_before.0 + 4, draws_before.1 + 4));
    app.world_mut().despawn(second_camera);
    let draws_before = draw_totals(&app);
    app.update();
    let render = app.get_sub_app(RenderApp).unwrap();
    let views = render
        .world
        .resource::<prism_render_app::ExtractedVisibilityViews>();
    assert_eq!(views.len(), 1);
    let work = &views.iter().next().unwrap().work;
    assert_eq!(
        work.iter().filter(|item| item.scene == other_scene).count(),
        1
    );
    assert_eq!(
        work.iter().filter(|item| item.scene == owned_scene).count(),
        1
    );
    assert_eq!(draw_totals(&app), (draws_before.0 + 2, draws_before.1 + 2));
}

// Keep both producers on the ordinary PhysicsSurface/visibility path. Disjoint
// layers make an accidental union or reuse of the first camera's work observable.
fn physics_surface_multiview_fixture() -> (App, [Entity; 2], [Entity; 2]) {
    let (mut app, first_source) = fixture(false);
    let first_camera = {
        let mut query = app.world_mut().query::<(Entity, &PrismCamera)>();
        query.iter(app.world()).next().unwrap().0
    };
    let frustum = *app.world().get::<PrismFrustum>(first_camera).unwrap();
    let mut camera = PrismCamera::new(Mat4::IDENTITY, [0, 0, 4, 4]);
    camera.layer_mask = 1;
    *app.world_mut()
        .get_mut::<PrismCamera>(first_camera)
        .unwrap() = camera;
    camera.viewport = [4, 2, 4, 6];
    camera.layer_mask = 2;
    let second_camera = app
        .world_mut()
        .spawn((camera, frustum, GlobalTransform::IDENTITY));
    let authored = app.world().get::<MpmBinding>(first_source).unwrap().clone();
    let mut surface = *app.world().get::<PhysicsSurface>(first_source).unwrap();
    surface.render_layers = 1;
    *app.world_mut()
        .get_mut::<PhysicsSurface>(first_source)
        .unwrap() = surface;
    surface.geometry = GeometryHandle::new(2, 1);
    surface.render_layers = 2;
    let second_source = app.world_mut().spawn((authored, surface));
    (
        app,
        [first_source, second_source],
        [first_camera, second_camera],
    )
}

fn assert_physics_surface_view_work(app: &App, sources: [Entity; 2], cameras: [Entity; 2]) {
    use prism_render_app::{ExtractedVisibilityViews, RenderPhase, SurfaceViewQueues};

    let render = app.get_sub_app(RenderApp).unwrap();
    let views = render.world.resource::<ExtractedVisibilityViews>();
    let queues = render.world.resource::<SurfaceViewQueues>();
    assert_eq!(views.len(), 2);
    assert!(views.rejected().is_empty());
    assert_eq!(queues.len(), 2);
    assert!(queues.is_ready(), "queue preparation: {:?}", queues.error());
    assert!(queues.rejections().is_empty());
    let mut offsets = Vec::new();
    for (source, camera) in sources.into_iter().zip(cameras) {
        let published = binding(app, source);
        let scene = app
            .world()
            .resource::<PrismRenderScene>()
            .handle_for(published.proxy)
            .unwrap();
        let mesh = render
            .world
            .resource::<RenderAssets<RenderMesh>>()
            .get(published.mesh)
            .expect("PhysicsSurface reached native GPU mesh preparation");
        assert!(mesh.element_count() > 0);
        assert!(!mesh.buffers.vertices.is_empty());
        let view = views
            .get(camera)
            .expect("camera passed real visibility extraction");
        assert_eq!(view.work.len(), 1, "layers must not union camera work");
        assert_eq!(view.work[0].scene, scene);
        assert_eq!(view.work[0].geometry, published.geometry);
        let queued = queues.get(camera).expect("camera has its own draw queue");
        assert_eq!(queued.surface, view.surface);
        assert_eq!(
            queued.surface.viewport,
            app.world().get::<PrismCamera>(camera).unwrap().viewport
        );
        assert_eq!(queued.queues.len(), 1);
        let mut camera_offsets = Vec::new();
        for phase in RenderPhase::ORDER {
            for (index, item) in queued.queues.phase(phase).iter().enumerate() {
                assert_eq!(item.scene, scene);
                assert_eq!(item.geometry, published.geometry);
                assert!(item.count > 0);
                camera_offsets.extend(
                    queued
                        .queues
                        .dynamic_bind_groups(phase, index)
                        .iter()
                        .flat_map(|group| group.dynamic_offsets.iter().copied()),
                );
            }
        }
        assert!(!camera_offsets.is_empty(), "real canonical frame bindings");
        offsets.push(camera_offsets);
    }
    assert_ne!(
        queues.get(cameras[0]).unwrap().frame_slot,
        queues.get(cameras[1]).unwrap().frame_slot
    );
    assert_ne!(offsets[0], offsets[1], "camera uniforms must not alias");
}

fn physics_surface_target(
    app: &App,
    camera: Entity,
    output: prism_render_app::surface_view_targets::SurfaceViewOutput,
) -> Option<(
    prism_render_driver::TextureId,
    prism_render_driver::TextureViewId,
)> {
    use prism_render_app::surface_view_targets::{SurfaceViewTargetKey, SurfaceViewTargets};
    use prism_render_app::{RenderRuntimeResource, RenderViewport};
    use prism_render_driver_null::NullDevice;

    let render = app.get_sub_app(RenderApp).unwrap();
    let runtime = render
        .world
        .resource::<RenderRuntimeResource<NullInstance>>()
        .runtime();
    let viewport = app.world().get::<PrismCamera>(camera).unwrap().viewport;
    let extent = RenderViewport::new(viewport[2], viewport[3]);
    render
        .world
        .resource::<SurfaceViewTargets<NullDevice>>()
        .get(runtime, SurfaceViewTargetKey::new(camera, output, extent))
        .map(|target| {
            assert_eq!(
                target.viewport(),
                extent,
                "attachments use camera-local extent"
            );
            (target.texture(), target.view())
        })
}

#[test]
fn physics_surface_multiview_offscreen_records_independent_work_and_recovers_local_rejection() {
    use prism_render_app::surface_view_targets::SurfaceViewOutput;

    let (mut app, sources, cameras) = physics_surface_multiview_fixture();
    app.update();
    freeze(&mut app);
    assert_physics_surface_view_work(&app, sources, cameras);
    assert_eq!(draw_totals(&app), (2, 2));
    let output = SurfaceViewOutput::Offscreen(0);
    let first_target = physics_surface_target(&app, cameras[0], output).unwrap();
    let second_target = physics_surface_target(&app, cameras[1], output).unwrap();
    assert_ne!(first_target.0, second_target.0);
    assert_ne!(first_target.1, second_target.1);
    let stats = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<RenderFrameStats>();
    assert_eq!(stats.frames_submitted, 1);
    assert_eq!(stats.frames_failed, 0);
    assert!(stats.surface_view_error.is_none());
    assert!(stats.surface_view_output_rejections.is_empty());

    // The rect remains a valid camera input but no longer fits this output.
    app.world_mut()
        .get_mut::<PrismCamera>(cameras[1])
        .unwrap()
        .viewport = [6, 2, 4, 6];
    app.update();
    assert_physics_surface_view_work(&app, sources, cameras);
    assert_eq!(draw_totals(&app), (4, 3));
    assert_eq!(
        physics_surface_target(&app, cameras[0], output),
        Some(first_target)
    );
    assert_eq!(physics_surface_target(&app, cameras[1], output), None);
    let stats = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<RenderFrameStats>();
    assert_eq!(stats.frames_submitted, 2);
    assert_eq!(stats.frames_failed, 0);
    assert!(stats.surface_view_error.is_none());
    assert_eq!(stats.surface_view_output_rejections.len(), 1);
    let rejected = &stats.surface_view_output_rejections[0];
    assert_eq!(rejected.camera, cameras[1]);
    assert_eq!(rejected.output, output);
    assert_eq!(rejected.viewport, [6, 2, 4, 6]);
    assert_eq!(
        rejected.output_viewport,
        prism_render_app::RenderViewport::new(8, 8)
    );

    app.world_mut()
        .get_mut::<PrismCamera>(cameras[1])
        .unwrap()
        .viewport = [4, 2, 4, 6];
    app.update();
    assert_physics_surface_view_work(&app, sources, cameras);
    assert_eq!(draw_totals(&app), (6, 5));
    assert_eq!(
        physics_surface_target(&app, cameras[0], output),
        Some(first_target)
    );
    assert!(physics_surface_target(&app, cameras[1], output).is_some());
    let stats = app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<RenderFrameStats>();
    assert_eq!(stats.frames_submitted, 3);
    assert_eq!(stats.frames_failed, 0);
    assert!(stats.surface_view_output_rejections.is_empty());
}

#[test]
fn physics_surface_multiview_window_rejection_does_not_poison_other_camera_or_output() {
    use prism_render_app::surface_view_targets::SurfaceViewOutput;
    use prism_render_app::{
        RenderViewport, WindowFrameStatus, WindowId, WindowRenderRequests, WindowRenderTargets,
    };

    struct NullWindow;
    impl raw_window_handle::HasWindowHandle for NullWindow {
        fn window_handle(
            &self,
        ) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError> {
            Err(raw_window_handle::HandleError::Unavailable)
        }
    }
    impl raw_window_handle::HasDisplayHandle for NullWindow {
        fn display_handle(
            &self,
        ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError> {
            Err(raw_window_handle::HandleError::Unavailable)
        }
    }

    let (mut app, sources, cameras) = physics_surface_multiview_fixture();
    app.world_mut()
        .get_mut::<PrismCamera>(cameras[1])
        .unwrap()
        .viewport = [8, 2, 4, 6];
    let small = WindowId(71);
    let large = WindowId(72);
    let requests = app
        .world_mut()
        .resource_mut::<WindowRenderRequests<NullInstance>>();
    requests.attach(small, Arc::new(NullWindow), RenderViewport::new(8, 8));
    requests.attach(large, Arc::new(NullWindow), RenderViewport::new(12, 8));
    app.update();
    freeze(&mut app);
    assert_physics_surface_view_work(&app, sources, cameras);
    // Two camera queues, but three accepted camera/output pairs are recorded.
    assert_eq!(draw_totals(&app), (2, 3));
    let small_output = SurfaceViewOutput::Window(small);
    let large_output = SurfaceViewOutput::Window(large);
    let first_small = physics_surface_target(&app, cameras[0], small_output).unwrap();
    let first_large = physics_surface_target(&app, cameras[0], large_output).unwrap();
    let second_large = physics_surface_target(&app, cameras[1], large_output).unwrap();
    assert_ne!(first_small.0, first_large.0);
    assert_ne!(first_large.0, second_large.0);
    assert_eq!(physics_surface_target(&app, cameras[1], small_output), None);
    let render = app.get_sub_app(RenderApp).unwrap();
    let stats = render.world.resource::<RenderFrameStats>();
    assert_eq!(stats.frames_submitted, 2);
    assert_eq!(stats.frames_failed, 0);
    assert!(stats.surface_view_error.is_none());
    assert_eq!(stats.surface_view_output_rejections.len(), 1);
    let rejected = &stats.surface_view_output_rejections[0];
    assert_eq!(rejected.camera, cameras[1]);
    assert_eq!(rejected.output, small_output);
    assert_eq!(rejected.viewport, [8, 2, 4, 6]);
    assert_eq!(rejected.output_viewport, RenderViewport::new(8, 8));
    let windows = render.world.resource::<WindowRenderTargets<NullInstance>>();
    for id in [small, large] {
        assert!(matches!(
            windows.status(id),
            Some(WindowFrameStatus::Presented { .. })
        ));
    }

    assert!(app
        .world_mut()
        .resource_mut::<WindowRenderRequests<NullInstance>>()
        .remove(small));
    app.update();
    assert_physics_surface_view_work(&app, sources, cameras);
    assert_eq!(draw_totals(&app), (4, 5));
    assert_eq!(physics_surface_target(&app, cameras[0], small_output), None);
    assert_eq!(
        physics_surface_target(&app, cameras[0], large_output),
        Some(first_large)
    );
    assert_eq!(
        physics_surface_target(&app, cameras[1], large_output),
        Some(second_large)
    );
    let render = app.get_sub_app(RenderApp).unwrap();
    let stats = render.world.resource::<RenderFrameStats>();
    assert_eq!(stats.frames_submitted, 3);
    assert_eq!(stats.frames_failed, 0);
    assert!(stats.surface_view_output_rejections.is_empty());
    assert!(matches!(
        render
            .world
            .resource::<WindowRenderTargets<NullInstance>>()
            .status(large),
        Some(WindowFrameStatus::Presented { .. })
    ));
}
