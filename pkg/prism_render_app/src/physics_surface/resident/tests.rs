//! Consumer contract tests. Native tests use the renderer's actual host tuple;
//! no second physics device, particle readback or CPU Mesh is involved.
//! Native acceptance includes ordinary visibility extraction, camera queues,
//! graph-local depth attachments, indirect raster and GBuffer coverage readback.

use std::ops::Range;
use std::sync::Mutex;

use prism_math::{Frustum, Mat4, Plane};
use prism_physics_ecs::core::mpm::{Grid, MaterialPoints, MpmConfig, MpmMaterial, MpmSolver};
use prism_physics_ecs::Vec3 as PhysicsVec3;
use prism_physics_gpu::{MpmBackendPolicy, MpmRuntime, MpmRuntimeConfig};
use prism_render_architecture::gpu_scene::{SceneHandle, SceneMaterialHandle};
use prism_render_driver::{
    BufferDescriptor, DepthLoadOp, Extent3d, IndexFormat, Pass, RenderCommand, RenderDevice,
    RenderPipelineId,
};
use prism_render_graph::PassFlags;
use prism_render_material::fallback_material_record;

use super::*;
use crate::frame::{
    finalize_surface_view_graph, prepare_surface_view_graph, FrameGraphTextureImports,
    SurfaceViewGraphInput,
};
use crate::queue::RenderQueues;
use crate::surface_view_frame::SurfaceViewQueues;
use crate::target::RenderTarget;
use crate::visibility::{cull_views, sync_scene, PrismCamera, PrismFrustum, PrismRenderable};

fn config() -> ResidentSurfaceConfig {
    ResidentSurfaceConfig {
        origin: PhysicsVec3::splat(0.8),
        nodes: [9; 3],
        dx: 0.05,
        radius: 0.16,
        iso: 0.13,
        max_field_nodes: 729,
        max_cells: 512,
        max_sample_visits: 729,
        max_vertices: 512 * 36,
        max_live_publications: 4,
    }
}

fn solver() -> MpmSolver {
    let mut particles = MaterialPoints::new();
    particles.spawn(PhysicsVec3::ONE, PhysicsVec3::ZERO, 1.0, 0.001);
    MpmSolver::new(
        particles,
        Grid::new(16, 16, 16, 0.1, PhysicsVec3::ZERO),
        MpmMaterial::default(),
        MpmConfig::new(0.001, PhysicsVec3::new(0.0, -9.81, 0.0)),
    )
}

fn native() -> Option<(RenderRuntime<WgpuInstance>, ResidentSurfaceHost, MpmRuntime)> {
    let runtime = match RenderRuntime::headless(WgpuInstance::new(), Extent3d::new_2d(8, 8)) {
        Ok(runtime) => runtime,
        Err(error) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "GPU required: {error:?}"
            );
            eprintln!("resident consumer native test skipped: {error:?}");
            return None;
        }
    };
    let host = ResidentSurfaceHost::from_runtime(&runtime);
    let producer = MpmRuntime::with_gpu_context(
        solver(),
        MpmRuntimeConfig {
            backend: MpmBackendPolicy::RequireGpu,
            max_steps_per_advance: 1,
        },
        host.physics_host().0,
    )
    .unwrap();
    Some((runtime, host, producer))
}

fn snapshot(surface: ResidentSurface, revision: u64) -> MpmResidentSurfaceSnapshot {
    MpmResidentSurfaceSnapshot {
        epoch: 1,
        revision,
        version: 1,
        tick: 1,
        surface,
    }
}

fn authoring() -> PhysicsSurface {
    PhysicsSurface::new(
        GeometryHandle::new(7, 1),
        SceneMaterialHandle::new(3, 1),
        41,
    )
}

fn world(host: &ResidentSurfaceHost) -> World {
    let mut world = World::new();
    world.insert_resource(host.clone());
    world.insert_resource(host.physics_host());
    world.insert_resource(PhysicsResidentSurfaceRuntime::default());
    let mut scene = PrismRenderScene::default();
    scene.insert_material(fallback_material_record(authoring().material, 1));
    world.insert_resource(scene);
    world
}

fn source(world: &mut World, surface: ResidentSurface) -> Entity {
    world.spawn((
        PhysicsResidentSurface(authoring()),
        MpmBinding::with_backend(solver(), MpmBackendPolicy::RequireGpu, 1),
        snapshot(surface, 1),
        // The producer has already emitted world positions. Never inherit this.
        GlobalTransform::from_transform(&prism_transform::Transform::from_xyz(90.0, 80.0, 70.0)),
    ))
}

fn registry() -> SceneRegistry {
    let mut registry = SceneRegistry::new();
    registry.insert_material(fallback_material_record(authoring().material, 1));
    registry
}

#[test]
fn resident_vertex_and_indirect_layout_exactly_match_producer_abi() {
    assert_eq!(RESIDENT_SURFACE_ABI, 1);
    assert_eq!(size_of::<SurfaceVertex>(), 32);
    assert_eq!(std::mem::offset_of!(SurfaceVertex, position), 0);
    assert_eq!(std::mem::offset_of!(SurfaceVertex, normal), 16);
    assert_eq!(size_of::<SurfaceDrawIndirect>(), 16);
    let class = resident_mesh_class();
    assert_eq!(class.topology, PrimitiveTopology::TriangleList);
    assert_eq!(class.layout.len(), 1);
    let layout = &class.layout[0];
    assert_eq!(
        (layout.array_stride, layout.step_mode),
        (32, VertexStepMode::Vertex)
    );
    assert_eq!(layout.attributes.len(), 2);
    assert_eq!(
        layout.attributes[0],
        VertexAttribute {
            format: VertexFormat::Float32x3,
            offset: 0,
            shader_location: 0,
        }
    );
    assert_eq!(
        layout.attributes[1],
        VertexAttribute {
            format: VertexFormat::Float32x3,
            offset: 16,
            shader_location: 1,
        }
    );
}

#[test]
fn resident_bounds_are_authored_conservative_and_reject_nonfinite_domains() {
    let cfg = config();
    let bounds = surface_bounds(cfg).unwrap();
    let lowered = crate::visibility::scene_bounds(&bounds, &GlobalTransform::IDENTITY);
    let (min, max) = cfg.bounds();
    for axis in 0..3 {
        let lo = lowered.center[axis] - lowered.half_extents[axis];
        let hi = lowered.center[axis] + lowered.half_extents[axis];
        assert!((lo - min[axis]).abs() < 1.0e-6);
        assert!((hi - max[axis]).abs() < 1.0e-6);
    }
    for value in [f32::NAN, f32::INFINITY, -1.0, 0.0] {
        let mut bad = cfg;
        bad.dx = value;
        assert_eq!(
            surface_bounds(bad),
            Err(ResidentSurfaceRejection::InvalidBounds)
        );
    }
}

#[derive(Default)]
struct Recorder {
    pipelines: usize,
    vertices: usize,
}
impl MeshRecorder for Recorder {
    fn set_pipeline(&mut self, _: RenderPipelineId) {
        self.pipelines += 1;
    }
    fn set_vertex_buffer(
        &mut self,
        slot: u32,
        _: BufferId,
        offset: u64,
        _: Option<core::num::NonZeroU64>,
    ) {
        assert_eq!((slot, offset), (0, 0));
        self.vertices += 1;
    }
    fn set_index_buffer(
        &mut self,
        _: BufferId,
        _: IndexFormat,
        _: u64,
        _: Option<core::num::NonZeroU64>,
    ) {
        panic!("no index buffer")
    }
    fn draw(&mut self, _: Range<u32>, _: Range<u32>) {
        panic!("no direct count")
    }
    fn draw_indexed(&mut self, _: Range<u32>, _: i32, _: Range<u32>) {
        panic!("no indexed draw")
    }
    fn draw_indexed_indirect(&mut self, _: BufferHandle, _: u64) {
        panic!("ABI is not indexed")
    }
    fn multi_draw_indirect(&mut self, _: BufferHandle, _: u64, _: u32, _: u32) {
        panic!("ABI is not indexed")
    }
}

fn phase_item(graph: &mut RenderGraph, draw: DrawFunctionId) -> PhaseItem {
    let args = graph.import_buffer(
        "test indirect",
        BufferDesc::new(16, BufferUsages::INDIRECT),
        ImportedBuffer {
            buffer: BufferId::from_parts(1, 1),
            entry_state: BufferState::initial(),
        },
    );
    PhaseItem {
        pipeline: RenderPipelineId::from_parts(1, 1),
        draw,
        geometry: authoring().geometry,
        vertices: vec![BufferId::from_parts(2, 1)],
        indices: None,
        first: 0,
        count: 0,
        base_vertex: 0,
        indirect: Some(IndirectArgs {
            args,
            offset: 0,
            count: 1,
            stride: 16,
        }),
        lod_level: 0,
        material: authoring().material,
        scene: SceneHandle::new(4, 1),
        order: 0,
    }
}

#[test]
fn resident_draw_uses_only_nonindexed_indirect_and_canonical_material_contract() {
    let mut functions = canonical::registry();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let captured = calls.clone();
    let draws = register_resident_draws(&mut functions, move |_, buffer, offset| {
        captured.lock().unwrap().push((buffer, offset));
    });
    assert_eq!(
        functions.dynamic_bind_group_contracts(draws.surface),
        functions.dynamic_bind_group_contracts(canonical::MESH)
    );
    assert!(functions
        .dynamic_bind_group_contracts(draws.unbound)
        .is_empty());
    let mut graph = RenderGraph::new(Extent3d::new_2d(8, 8));
    let item = phase_item(&mut graph, draws.unbound);
    let mut recorder = Recorder::default();
    functions.call(draws.unbound, &item, &mut recorder);
    assert_eq!((recorder.pipelines, recorder.vertices), (1, 1));
    assert_eq!(
        *calls.lock().unwrap(),
        vec![(item.indirect.unwrap().args, 0)]
    );
}

#[test]
fn resident_draw_never_falls_back_on_incomplete_or_indexed_queue_plumbing() {
    let mut graph = RenderGraph::new(Extent3d::new_2d(8, 8));
    let original = phase_item(&mut graph, DrawFunctionId(0));
    for case in 0..9 {
        let mut item = original.clone();
        match case {
            0 => item.indirect = None,
            1 => item.indirect.as_mut().unwrap().stride = 20,
            2 => item.count = config().max_vertices,
            3 => item.indices = Some((BufferId::from_parts(3, 1), IndexFormat::Uint32)),
            4 => item.vertices.push(BufferId::from_parts(4, 1)),
            5 => item.first = 1,
            6 => item.base_vertex = 1,
            7 => item.indirect.as_mut().unwrap().count = 2,
            _ => item.indirect.as_mut().unwrap().offset = 16,
        }
        let mut recorder = Recorder::default();
        let calls = std::sync::atomic::AtomicUsize::new(0);
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            record_resident(&item, &mut recorder, &|_, _, _| {
                calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            });
        }))
        .is_err());
        assert_eq!((recorder.pipelines, recorder.vertices), (0, 0));
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 0);
    }
}

#[test]
fn null_native_recorder_preserves_sorted_split_leases_until_explicit_release() {
    use crate::mesh_pipeline::{MeshPipelineKey, MeshPipelineProvider};
    use crate::queue::ExternalIndirectDraw;
    use prism_render_architecture::shader_package::{ExecutionFamily, ModuleId, PermutationIndex};
    use prism_render_driver::{DeviceDescriptor, Instance, RequestAdapterOptions};

    let instance = prism_render_driver_null::NullInstance::new();
    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .unwrap();
    let (device, _) = instance
        .create_device(&adapter, &DeviceDescriptor::default())
        .unwrap();
    let pipelines = crate::MeshPipelines::surface_encode(&device);
    let variant = MeshPipelineKey {
        execution_family: ExecutionFamily::FusedBuiltin,
        response_module_id: ModuleId::SPINE,
        permutation_index: PermutationIndex::ZERO,
        fallback_permutation: None,
        color_format: Some(TextureFormat::Rgba16Float),
        depth_format: Some(TextureFormat::Depth32Float),
        sample_count: 1,
        topology: PrimitiveTopology::TriangleList,
    };
    let mut descriptor = pipelines.descriptor(&variant);
    descriptor.vertex.buffers = resident_mesh_class().layout;
    let pipeline = device.create_render_pipeline(&descriptor);
    let vertex = device.create_buffer(&BufferDescriptor::new(96, BufferUsages::VERTEX));
    let args = [
        device.create_buffer(&BufferDescriptor::new(16, BufferUsages::INDIRECT)),
        device.create_buffer(&BufferDescriptor::new(16, BufferUsages::INDIRECT)),
    ];
    let owners = [Arc::new(10_u32), Arc::new(20_u32)];
    let weak = owners.each_ref().map(Arc::downgrade);
    let mut functions = canonical::registry();
    let draws = register_resident_draws(&mut functions, |recorder, args, offset| {
        recorder.draw_indirect(args, offset);
    });
    let mut queues = RenderQueues::new();
    let mut scratch = RenderGraph::new(Extent3d::new_2d(8, 8));
    for index in 0..2 {
        let mut item = phase_item(&mut scratch, draws.unbound);
        item.pipeline = pipeline;
        item.vertices = vec![vertex];
        item.indirect = None;
        item.order = 1 - index as u64;
        queues.push_with_external_indirect(
            crate::RenderPhase::Opaque,
            item,
            Vec::new(),
            Some(ExternalIndirectDraw {
                args: args[index],
                vertices: vec![(vertex, 96)],
                owner: owners[index].clone(),
            }),
        );
    }
    queues.sort();
    let mut split = RenderQueues::new();
    for index in 0..2 {
        let external = queues
            .external_indirect(crate::RenderPhase::Opaque, index)
            .unwrap();
        assert_eq!(external.args, args[1 - index]);
        assert_eq!(
            *external.owner.downcast_ref::<u32>().unwrap(),
            *owners[1 - index]
        );
        queues.copy_item_to(crate::RenderPhase::Opaque, index, &mut split);
    }
    let target = RenderTarget::new(&device, Extent3d::new_2d(8, 8));
    let graph =
        crate::frame::target_graph_output_with_trace(&target, &split, &functions, None, None).0;
    assert!(split
        .phase(crate::RenderPhase::Opaque)
        .iter()
        .all(|item| item.indirect.is_none()));
    queues.clear();
    split.clear();
    drop(owners);
    assert!(weak.iter().all(|owner| owner.upgrade().is_some()));
    let recorded = graph.record(&device).unwrap();
    assert_eq!(recorded.allocations().external_owner_count(), 2);
    let mut recorded_args = Vec::new();
    for pass in &recorded.commands().passes {
        if let Pass::Render { commands, .. } = pass {
            for command in commands {
                match command {
                    RenderCommand::DrawIndirect { buffer, offset } => {
                        assert_eq!(*offset, 0);
                        recorded_args.push(*buffer);
                    }
                    RenderCommand::Draw { .. }
                    | RenderCommand::DrawIndexed { .. }
                    | RenderCommand::DrawIndexedIndirect { .. }
                    | RenderCommand::MultiDrawIndirect { .. } => {
                        panic!("resident ABI must record only native nonindexed indirect draws");
                    }
                    _ => {}
                }
            }
        }
    }
    assert_eq!(recorded_args, vec![args[1], args[0]]);
    recorded.release(&device); // Explicitly abandon an unsubmitted graph.
    assert!(weak.iter().all(|owner| owner.upgrade().is_none()));
    target.destroy(&device);
    for buffer in args {
        device.destroy_buffer(buffer);
    }
    device.destroy_buffer(vertex);
    device.destroy_render_pipeline(pipeline);
}

#[test]
fn resident_class_retirement_preserves_foreign_slots_and_live_references() {
    let mut imports = ResidentSurfaceImports::default();
    let mut registry = registry();
    for class in [40, 41, 42, 43] {
        registry.mesh_classes.insert(class, resident_mesh_class());
    }
    // Class 40 was preexisting and identical: it is not ours to remove.
    imports.owned_classes.extend([41, 42, 43]);
    let foreign = MeshClass::new(Vec::new(), PrimitiveTopology::LineList);
    registry.mesh_classes.insert(42, foreign.clone());
    let handle = GeometryHandle::new(9, 1);
    registry.insert_geometry(GeometryRecord {
        handle,
        vertex_buffer_class: 43,
        ..Default::default()
    });
    imports.retire_unused_classes(&mut registry);
    assert_eq!(registry.mesh_class(40), Some(&resident_mesh_class()));
    assert!(registry.mesh_class(41).is_none());
    assert_eq!(registry.mesh_class(42), Some(&foreign));
    assert_eq!(imports.owned_classes, BTreeSet::from([43]));
    registry.remove_geometry(handle);
    imports.retire_unused_classes(&mut registry);
    assert!(registry.mesh_class(43).is_none());
    assert!(imports.owned_classes.is_empty());
}

#[test]
fn native_import_uses_original_table_and_rejects_independent_adoption() {
    let Some((runtime, host, mut producer)) = native() else {
        return;
    };
    let surface = producer.publish_surface(config()).unwrap();
    let lease = host.import(&surface).unwrap();
    assert!(host.matches_runtime(&runtime));
    assert!(host.matches_physics_host(&host.physics_host()));
    assert_eq!(
        host.device.wgpu_buffer(lease.vertex_buffer()),
        *surface.vertices()
    );
    assert_eq!(
        host.device.wgpu_buffer(lease.indirect_buffer()),
        *surface.indirect()
    );
    assert_eq!(lease.vertex_bytes(), u64::from(config().max_vertices) * 32);
    let readopted = ResidentSurfaceHost::from_runtime(&runtime);
    assert!(!readopted.matches_physics_host(&host.physics_host()));
    assert!(!lease.is_for_host(&readopted));
    assert!(matches!(
        readopted.import(&surface),
        Err(ResidentSurfaceRejection::WrongDevice)
    ));
    assert!(runtime.wait_idle());
}

#[test]
fn native_graph_imports_are_local_and_pin_publication_backpressure() {
    let Some((runtime, host, mut producer)) = native() else {
        return;
    };
    let mut cfg = config();
    cfg.max_live_publications = 1;
    let surface = producer.publish_surface(cfg).unwrap();
    let lease = host.import(&surface).unwrap();
    let weak = Arc::downgrade(&lease);
    let mut first = RenderGraph::new(Extent3d::new_2d(8, 8));
    let mut second = RenderGraph::new(Extent3d::new_2d(16, 4));
    second.import_buffer(
        "different ordinal",
        BufferDesc::new(16, BufferUsages::INDIRECT),
        ImportedBuffer {
            buffer: lease.indirect_buffer(),
            entry_state: BufferState::initial(),
        },
    );
    let args_a = lease.import_indirect_once(&mut first);
    let args_b = lease.import_indirect(&mut second, |graph, buffer, desc| {
        assert_eq!(desc.size, 16);
        assert_eq!(desc.usage, BufferUsages::INDIRECT);
        graph.import_buffer(
            "second graph args",
            desc,
            ImportedBuffer {
                buffer,
                entry_state: BufferState::initial(),
            },
        )
    });
    assert_ne!(
        args_a.args, args_b.args,
        "never reuse a first graph's local ordinal"
    );
    assert_eq!((args_b.offset, args_b.count, args_b.stride), (0, 1, 16));
    drop(surface);
    drop(lease);
    assert!(weak.upgrade().is_some());
    assert!(matches!(
        producer.publish_surface(cfg),
        Err(prism_physics_gpu::mpm::gpu::surface::ResidentSurfaceError::InFlightLimit)
    ));
    drop(first);
    assert!(weak.upgrade().is_some());
    drop(second);
    assert!(weak.upgrade().is_none());
    assert!(producer.publish_surface(cfg).is_ok());
    assert!(runtime.wait_idle());
}

#[test]
fn native_graph_submission_holds_creating_owner_until_completion_and_packet_release() {
    let Some((runtime, host, mut producer)) = native() else {
        return;
    };
    let lease = host
        .import(&producer.publish_surface(config()).unwrap())
        .unwrap();
    let weak = Arc::downgrade(&lease);
    let mut graph = RenderGraph::new(Extent3d::new_2d(8, 8));
    let args = lease.import_indirect_once(&mut graph);
    graph.add_compute_pass(
        "retain external indirect",
        PassFlags::SIDE_EFFECT,
        |builder| {
            builder.read_indirect(args.args);
            |_| {}
        },
    );
    drop(lease);
    let packet = runtime.execute_owned(graph).unwrap();
    assert!(weak.upgrade().is_some());
    assert!(runtime.wait_idle());
    assert!(
        weak.upgrade().is_some(),
        "caller still owns the submitted packet"
    );
    drop(packet);
    assert!(weak.upgrade().is_none());
}

#[test]
fn native_publication_metadata_is_monotonic_within_an_epoch() {
    let Some((runtime, _host, mut producer)) = native() else {
        return;
    };
    let first = snapshot(producer.publish_surface(config()).unwrap(), 1);
    let second = snapshot(producer.publish_surface(config()).unwrap(), 2);
    assert_eq!(validate_publication(&first, &first), Ok(()));
    assert_eq!(validate_publication(&first, &second), Ok(()));
    assert_eq!(
        validate_publication(&second, &first),
        Err(ResidentSurfaceRejection::PublicationRegressed)
    );
    let mut inconsistent = second.clone();
    inconsistent.revision = first.revision;
    assert_eq!(
        validate_publication(&first, &inconsistent),
        Err(ResidentSurfaceRejection::PublicationInconsistent)
    );
    let mut inconsistent = first.clone();
    inconsistent.tick += 1;
    assert_eq!(
        validate_publication(&first, &inconsistent),
        Err(ResidentSurfaceRejection::PublicationInconsistent)
    );
    let mut reset = first.clone();
    reset.epoch += 1;
    assert_eq!(validate_publication(&second, &reset), Ok(()));
    assert!(runtime.wait_idle());
}

#[test]
fn native_registry_recovery_reuses_lease_and_preserves_foreign_replacements() {
    let Some((runtime, host, mut producer)) = native() else {
        return;
    };
    let mut world = world(&host);
    let source = source(&mut world, producer.publish_surface(config()).unwrap());
    publish(&mut world);
    let desired = world.resource::<PhysicsResidentSurfaceRuntime>();
    let geometry = desired.binding(source).unwrap().geometry;
    let class = authoring().vertex_buffer_class;
    let mut imports = ResidentSurfaceImports::default();
    let mut registry = registry();
    imports.reconcile(&host, desired, &mut registry);
    let lease = imports.entries[&geometry].lease.clone();
    let record = registry.geometry(geometry).unwrap().clone();

    for (remove_geometry, remove_class) in [(true, false), (false, true), (true, true)] {
        if remove_geometry {
            registry.remove_geometry(geometry);
        }
        if remove_class {
            registry.mesh_classes.remove(&class);
        }
        imports.reconcile(&host, desired, &mut registry);
        assert!(imports.rejections.is_empty());
        assert_eq!(registry.geometry(geometry), Some(&record));
        assert_eq!(registry.mesh_class(class), Some(&resident_mesh_class()));
        assert!(Arc::ptr_eq(&imports.entries[&geometry].lease, &lease));
        let epoch = registry.geometry_epoch();
        imports.reconcile(&host, desired, &mut registry);
        assert_eq!(registry.geometry_epoch(), epoch);
        assert!(Arc::ptr_eq(&imports.entries[&geometry].lease, &lease));
    }

    // Another generation at the same index is not a vacant registry slot.
    registry.remove_geometry(geometry);
    let foreign_geometry = GeometryHandle::new(geometry.index, geometry.generation + 1);
    let foreign_record = GeometryRecord {
        handle: foreign_geometry,
        ..record.clone()
    };
    registry.insert_geometry(foreign_record.clone());
    imports.reconcile(&host, desired, &mut registry);
    assert_eq!(
        imports.rejections.get(&source),
        Some(&ResidentSurfaceRejection::GeometryOccupied)
    );
    assert!(!imports.contains(geometry));
    assert_eq!(registry.geometry(foreign_geometry), Some(&foreign_record));
    assert_eq!(registry.mesh_class(class), Some(&resident_mesh_class()));

    registry.remove_geometry(foreign_geometry);
    imports.reconcile(&host, desired, &mut registry);
    assert!(imports.rejections.is_empty());
    assert!(imports.contains(geometry));
    let mut foreign_class = resident_mesh_class();
    foreign_class.topology = PrimitiveTopology::LineList;
    registry.insert_mesh_class(class, foreign_class.clone());
    imports.reconcile(&host, desired, &mut registry);
    assert_eq!(
        imports.rejections.get(&source),
        Some(&ResidentSurfaceRejection::ClassOccupied)
    );
    assert!(!imports.contains(geometry));
    assert!(registry.geometry(geometry).is_none());
    assert_eq!(registry.mesh_class(class), Some(&foreign_class));
    assert_eq!(
        host.device.wgpu_buffer(lease.vertex_buffer()),
        *lease.surface.vertices(),
        "registry retirement must not invalidate an externally held lease"
    );
    assert!(runtime.wait_idle());
}

#[test]
fn native_proxy_updates_stay_world_space_and_retirement_preserves_graph_lease() {
    let Some((runtime, host, mut producer)) = native() else {
        return;
    };
    let mut world = world(&host);
    let source = source(&mut world, producer.publish_surface(config()).unwrap());
    let mut imports = ResidentSurfaceImports::default();
    let mut registry = registry();
    publish(&mut world);
    let first = world
        .resource::<PhysicsResidentSurfaceRuntime>()
        .binding(source)
        .unwrap();
    assert_eq!(
        world.get::<GlobalTransform>(first.proxy),
        Some(&GlobalTransform::IDENTITY)
    );
    assert_eq!(
        world.get::<PrismRenderable>(first.proxy).unwrap().flags & 1,
        1
    );
    imports.reconcile(
        &host,
        world.resource::<PhysicsResidentSurfaceRuntime>(),
        &mut registry,
    );
    assert!(registry.geometry_mesh(first.geometry).is_none());
    let epoch = registry.geometry_epoch();
    publish(&mut world);
    imports.reconcile(
        &host,
        world.resource::<PhysicsResidentSurfaceRuntime>(),
        &mut registry,
    );
    assert_eq!(
        registry.geometry_epoch(),
        epoch,
        "stable publication must not rewrite geometry"
    );
    let old = imports.entries[&first.geometry].lease.clone();
    let weak = Arc::downgrade(&old);
    let mut graph = RenderGraph::new(Extent3d::new_2d(8, 8));
    old.import_indirect_once(&mut graph);
    drop(old);
    let mut changed = authoring();
    changed.vertex_buffer_class += 1;
    world.insert(
        source,
        (
            PhysicsResidentSurface(changed),
            snapshot(producer.publish_surface(config()).unwrap(), 2),
        ),
    );
    publish(&mut world);
    let next = world
        .resource::<PhysicsResidentSurfaceRuntime>()
        .binding(source)
        .unwrap();
    assert_eq!(
        next.proxy, first.proxy,
        "full proxy Entity is stable across publications"
    );
    imports.reconcile(
        &host,
        world.resource::<PhysicsResidentSurfaceRuntime>(),
        &mut registry,
    );
    assert!(registry
        .mesh_class(authoring().vertex_buffer_class)
        .is_none());
    assert!(registry.mesh_class(changed.vertex_buffer_class).is_some());
    assert!(weak.upgrade().is_some());
    world.remove::<PhysicsResidentSurface>(source);
    publish(&mut world);
    imports.reconcile(
        &host,
        world.resource::<PhysicsResidentSurfaceRuntime>(),
        &mut registry,
    );
    assert!(world.get::<PrismRenderable>(first.proxy).is_none());
    assert!(!imports.contains(first.geometry));
    assert!(registry.geometry(first.geometry).is_none());
    assert!(registry.mesh_class(changed.vertex_buffer_class).is_none());
    assert!(
        weak.upgrade().is_some(),
        "source removal is not a completion fence"
    );
    drop(graph);
    assert!(weak.upgrade().is_none());
    assert!(runtime.wait_idle());
}

#[test]
fn native_resident_proxy_enters_two_real_camera_culls_and_resolves_depth_per_view() {
    let Some((runtime, host, mut producer)) = native() else {
        return;
    };
    let mut world = world(&host);
    let source = source(&mut world, producer.publish_surface(config()).unwrap());
    let frustum = PrismFrustum(Frustum::from_planes([
        Plane::new(Vec3::X, 10.0),
        Plane::new(-Vec3::X, 10.0),
        Plane::new(Vec3::Y, 10.0),
        Plane::new(-Vec3::Y, 10.0),
        Plane::new(Vec3::Z, 10.0),
        Plane::new(-Vec3::Z, 10.0),
    ]));
    let a = world.spawn((
        PrismCamera::new(Mat4::IDENTITY, [0, 0, 8, 8]),
        frustum,
        GlobalTransform::IDENTITY,
    ));
    let b = world.spawn((
        PrismCamera::new(Mat4::IDENTITY, [3, 1, 4, 6]),
        frustum,
        GlobalTransform::IDENTITY,
    ));
    publish(&mut world);
    sync_scene(&mut world);
    cull_views(&mut world);
    let scene = world.resource::<PrismRenderScene>();
    let proxy = world
        .resource::<PhysicsResidentSurfaceRuntime>()
        .binding(source)
        .unwrap()
        .proxy;
    let scene_handle = scene.handle_for(proxy).unwrap();
    let view_a = scene.view_result(a).unwrap();
    let view_b = scene.view_result(b).unwrap();
    assert_ne!(view_a.view.handle, view_b.view.handle);
    assert_ne!(view_a.view.viewport, view_b.view.viewport);
    assert_eq!(view_a.work.len(), 1);
    assert_eq!(view_b.work.len(), 1);
    assert_eq!(view_a.work[0].scene, scene_handle);
    assert_eq!(view_b.work[0].scene, scene_handle);
    let mut imports = ResidentSurfaceImports::default();
    let mut registry = registry();
    imports.reconcile(
        &host,
        world.resource::<PhysicsResidentSurfaceRuntime>(),
        &mut registry,
    );
    let draw = DrawFunctionId(9);
    let resolved_a = imports
        .resolve_passes(
            &host,
            &registry,
            &view_a.work[0],
            Some(TextureFormat::Depth32Float),
            1,
            draw,
        )
        .unwrap()
        .unwrap();
    let resolved_b = imports
        .resolve_passes(
            &host,
            &registry,
            &view_b.work[0],
            Some(TextureFormat::Depth24PlusStencil8),
            4,
            draw,
        )
        .unwrap()
        .unwrap();
    assert_eq!(resolved_a.len(), 1);
    assert_eq!(resolved_b.len(), 1);
    assert_eq!(
        resolved_a[0].request.variant.depth_format,
        Some(TextureFormat::Depth32Float)
    );
    assert_eq!(
        resolved_b[0].request.variant.depth_format,
        Some(TextureFormat::Depth24PlusStencil8)
    );
    assert_eq!(resolved_b[0].request.variant.sample_count, 4);
    assert_eq!(
        resolved_a[0].request.count, 0,
        "only GPU indirect supplies count"
    );
    assert!(Arc::ptr_eq(&resolved_a[0].lease, &resolved_b[0].lease));
    assert!(registry.geometry_mesh(authoring().geometry).is_none());
    // A rejected camera-local material lookup cannot alter the other request
    // or remove the shared immutable stream from the registry.
    let mut invalid_view_item = view_b.work[0];
    invalid_view_item.material = SceneMaterialHandle::new(99, 1);
    assert!(matches!(
        imports.resolve_passes(
            &host,
            &registry,
            &invalid_view_item,
            Some(TextureFormat::Depth32Float),
            1,
            draw
        ),
        Err(ResidentSurfaceRejection::MissingMaterial)
    ));
    assert!(imports
        .resolve_passes(
            &host,
            &registry,
            &view_a.work[0],
            Some(TextureFormat::Depth32Float),
            1,
            draw
        )
        .unwrap()
        .is_some());
    assert!(runtime.wait_idle());
}

fn camera_graph(
    render: &World,
    output: &RenderTarget,
    locals: &[(Entity, RenderTarget)],
) -> RenderGraph {
    let frame = render.resource::<SurfaceViewQueues>();
    assert_eq!(frame.error(), None);
    let views: Vec<_> = locals
        .iter()
        .map(|(camera, target)| {
            let view = frame.get(*camera).unwrap();
            SurfaceViewGraphInput {
                camera: *camera,
                order: 0,
                viewport: view.surface.viewport,
                exposure_stops: view.surface.exposure_stops,
                target,
                surface: view.surface,
                queues: &view.queues,
                lighting: None,
                upscale_pipeline: prism_render_driver::RenderPipelineId::from_parts(30, 1),
                upscale_bindings: prism_render_driver::BindGroupLayoutId::from_parts(31, 1),
            }
        })
        .collect();
    let prepared = prepare_surface_view_graph(
        output,
        &RenderQueues::new(),
        render.resource::<DrawFunctions>(),
        None,
        None,
        &views,
        &FrameGraphTextureImports::default(),
        crate::TaaOutput::PrimaryWindow,
    )
    .unwrap();
    let runtime =
        prism_render_runtime::RenderRuntime::new(prism_render_driver_null::NullInstance::default())
            .unwrap();
    finalize_surface_view_graph(
        prepared,
        None,
        None,
        &BTreeMap::new(),
        1,
        Some(&runtime),
        None,
        None,
        crate::TaaOutput::PrimaryWindow,
        &mut crate::TaaHistoryCache::default(),
    )
    .unwrap()
    .0
}

#[test]
fn native_camera_queues_raster_indirect_with_local_depth_and_retire_only_after_completion() {
    let Some((runtime, host, mut producer)) = native() else {
        return;
    };
    let device = runtime.device_handle();
    assert!(host.matches_device_queue(
        runtime.device(),
        runtime.queue(),
        runtime.device_generation()
    ));
    assert!(!host.matches_device_queue(
        runtime.device(),
        runtime.queue(),
        runtime.device_generation() + 1
    ));
    let mut main = world(&host);
    let good = source(&mut main, producer.publish_surface(config()).unwrap());
    main.get_mut::<PhysicsResidentSurface>(good)
        .unwrap()
        .0
        .render_layers = 1;
    // This second stream is visible only to B. It has a valid main-world
    // material but intentionally no renderer material registration. Admission
    // must reject B's item explicitly, not discard B or poison A's queue.
    let bad = source(&mut main, producer.publish_surface(config()).unwrap());
    let mut bad_authoring = authoring();
    bad_authoring.geometry = GeometryHandle::new(8, 1);
    bad_authoring.material = SceneMaterialHandle::new(99, 1);
    bad_authoring.render_layers = 2;
    *main.get_mut::<PhysicsResidentSurface>(bad).unwrap() = PhysicsResidentSurface(bad_authoring);
    main.resource_mut::<PrismRenderScene>()
        .insert_material(fallback_material_record(bad_authoring.material, 1));
    let frustum = PrismFrustum(Frustum::from_planes([
        Plane::new(Vec3::X, 10.0),
        Plane::new(-Vec3::X, 10.0),
        Plane::new(Vec3::Y, 10.0),
        Plane::new(-Vec3::Y, 10.0),
        Plane::new(Vec3::Z, 10.0),
        Plane::new(-Vec3::Z, 10.0),
    ]));
    let clip = Mat4::from_scale(Vec3::new(4.0, 4.0, 2.0))
        * Mat4::from_translation(Vec3::new(-1.0, -1.0, -0.75));
    // Look through the same world-space stream from the opposite Z direction.
    // Reverse X too so projected front-face winding is preserved. Both views
    // map the surface's complete Z extent inside the native [0, 1] depth range.
    let reverse_clip = Mat4::from_scale(Vec3::new(-4.0, 4.0, -2.0))
        * Mat4::from_translation(Vec3::new(-1.0, -1.0, -1.25));
    let a = main.spawn((
        PrismCamera {
            layer_mask: 1,
            ..PrismCamera::new(clip, [0, 0, 16, 12])
        },
        frustum,
        GlobalTransform::IDENTITY,
    ));
    let b = main.spawn((
        PrismCamera {
            layer_mask: 3,
            ..PrismCamera::new(reverse_clip, [16, 2, 8, 8])
        },
        frustum,
        GlobalTransform::IDENTITY,
    ));
    publish(&mut main);
    sync_scene(&mut main);
    cull_views(&mut main);
    assert_eq!(
        main.resource::<PrismRenderScene>()
            .view_result(a)
            .unwrap()
            .work
            .len(),
        1
    );
    assert_eq!(
        main.resource::<PrismRenderScene>()
            .view_result(b)
            .unwrap()
            .work
            .len(),
        2
    );

    let mut registry = registry();
    let mut imports = ResidentSurfaceImports::default();
    imports.reconcile(
        &host,
        main.resource::<PhysicsResidentSurfaceRuntime>(),
        &mut registry,
    );
    assert!(imports.rejections.is_empty());
    let weak = Arc::downgrade(&imports.entries[&authoring().geometry].lease);
    let indirect = imports.entries[&authoring().geometry]
        .lease
        .indirect_buffer();
    let vertex = imports.entries[&authoring().geometry].lease.vertex_buffer();
    let mut functions = canonical::registry();
    let draws = register_resident_draws(&mut functions, |recorder, args, offset| {
        recorder.draw_indirect(args, offset);
    });
    let pipelines = crate::MeshPipelines::surface_encode(device.as_ref());
    let mut material_registry = prism_render_material::MaterialRegistry::new(32);
    loop {
        let handle = material_registry.allocate().unwrap();
        if handle == authoring().material {
            material_registry
                .publish(fallback_material_record(handle, 1))
                .unwrap();
            break;
        }
        assert!(handle.index < authoring().material.index);
    }
    let mut materials = crate::material::MaterialParameterBuffers::new(
        device.as_ref(),
        32,
        256,
        32,
        BufferUsages::NONE,
    );
    materials.sync_registry(
        device.as_ref(),
        runtime.queue(),
        &material_registry,
        [authoring().material.index],
    );
    let mut render = World::new();
    render.insert_resource(host.clone());
    render.insert_resource(imports);
    render.insert_resource(draws);
    render.insert_resource(functions);
    render.insert_resource(registry);
    render.insert_resource(crate::render_asset::RenderAssets::<crate::mesh::RenderMesh>::default());
    render.insert_resource(crate::MeshPipelineSpecializer::new());
    render.insert_resource(pipelines);
    render.insert_resource(crate::queue::CanonicalMaterialBindings::new(1));
    render.insert_resource(materials);
    render.insert_resource(crate::RenderFrameStats::default());
    render.insert_resource(crate::RenderTransforms::default());
    render.insert_resource(crate::RenderRecord::new(
        crate::RenderViewport::new(24, 12),
        1,
    ));
    render.insert_resource(RenderRuntimeResource::new(runtime));
    crate::surface_views::extract_surface_views(&mut main, &mut render);
    crate::fabric_frame::extract_render_fabric_frame(&mut main, &mut render);
    crate::visibility_bridge::extract_visibility_views(&mut main, &mut render);
    assert_eq!(
        render.resource::<crate::ExtractedVisibilityViews>().len(),
        2
    );
    let mut schedule = prism_ecs::schedule::Schedule::new();
    schedule.add_systems(crate::queue_stage::fill_queues::<WgpuInstance>);
    schedule.run(&mut render);
    let frame = render.resource::<SurfaceViewQueues>();
    assert_eq!(frame.error(), None);
    let imports = render.resource::<ResidentSurfaceImports>();
    assert_eq!(imports.queue_rejections.len(), 1);
    assert_eq!(
        imports.queue_rejections.get(&(b, bad_authoring.geometry)),
        Some(&ResidentSurfaceRejection::MissingMaterial)
    );
    let mut offsets = Vec::new();
    for camera in [a, b] {
        let queues = &frame.get(camera).unwrap().queues;
        let items = queues.phase(crate::RenderPhase::Opaque);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].vertices, vec![vertex]);
        assert_eq!(items[0].count, 0);
        assert!(items[0].indices.is_none());
        assert!(
            items[0].indirect.is_none(),
            "persistent queues cannot carry graph-local handles"
        );
        assert_eq!(
            queues
                .external_indirect(crate::RenderPhase::Opaque, 0)
                .unwrap()
                .args,
            indirect
        );
        offsets
            .push(queues.dynamic_bind_groups(crate::RenderPhase::Opaque, 0)[0].dynamic_offsets[0]);
    }
    assert_ne!(
        offsets[0], offsets[1],
        "each camera owns its frame uniform slot"
    );

    let output = RenderTarget::new(device.as_ref(), Extent3d::new_2d(24, 12));
    let locals = [
        (
            a,
            RenderTarget::new(device.as_ref(), Extent3d::new_2d(16, 12)),
        ),
        (
            b,
            RenderTarget::new(device.as_ref(), Extent3d::new_2d(8, 8)),
        ),
    ];
    let recorded = camera_graph(&render, &output, &locals)
        .record(device.as_ref())
        .unwrap();
    assert_eq!(recorded.allocations().external_owner_count(), 2);
    let mut raster_views = BTreeSet::new();
    for pass in &recorded.commands().passes {
        if let Pass::Render {
            descriptor,
            commands,
        } = pass
        {
            if commands
                .iter()
                .any(|command| matches!(command, RenderCommand::DrawIndirect { .. }))
            {
                let depth = descriptor.depth_stencil_attachment.unwrap();
                let (camera, _) = locals
                    .iter()
                    .find(|(_, target)| target.depth_view() == depth.view)
                    .expect("resident raster must use a camera-local depth attachment");
                assert!(
                    raster_views.insert(*camera),
                    "each camera must raster exactly once"
                );
                assert_eq!(depth.depth.unwrap().load, DepthLoadOp::Load);
                assert!(commands.contains(&RenderCommand::DrawIndirect {
                    buffer: indirect,
                    offset: 0
                }));
                assert!(!commands.iter().any(|command| matches!(
                    command,
                    RenderCommand::Draw { .. }
                        | RenderCommand::DrawIndexed { .. }
                        | RenderCommand::DrawIndexedIndirect { .. }
                        | RenderCommand::MultiDrawIndirect { .. }
                )));
            }
        }
    }
    assert_eq!(raster_views, BTreeSet::from([a, b]));
    recorded.release(device.as_ref()); // Inspected commands were never submitted.
    let graph = camera_graph(&render, &output, &locals);
    assert!(main.despawn(good));
    assert!(main.despawn(bad));
    publish(&mut main);
    let mut imports = render.remove_resource::<ResidentSurfaceImports>().unwrap();
    imports.reconcile(
        &host,
        main.resource::<PhysicsResidentSurfaceRuntime>(),
        render.resource_mut::<SceneRegistry>(),
    );
    assert!(!imports.contains(authoring().geometry));
    render.insert_resource(imports);
    render.remove_resource::<SurfaceViewQueues>();
    assert!(
        weak.upgrade().is_some(),
        "graph retains retired queue/source publication"
    );
    let runtime = render
        .resource::<RenderRuntimeResource<WgpuInstance>>()
        .runtime();
    let packet = runtime.execute_owned(graph).unwrap();
    assert!(runtime.wait_idle());
    assert!(packet.is_complete());
    let mut view_normal_z = Vec::new();
    for (_, target) in &locals {
        let viewport = target.viewport();
        let pixels = runtime
            .queue()
            .read_texture_rgba16f(target.normal_texture(), viewport.width, viewport.height)
            .expect("physics-surface normal readback must complete");
        let covered: Vec<_> = pixels.iter().filter(|pixel| pixel[3] > 0.5).collect();
        assert!(
            !covered.is_empty(),
            "native GPU indirect draw must cover pixels in each camera"
        );
        assert!(pixels
            .iter()
            .all(|pixel| pixel.iter().all(|channel| channel.is_finite())));
        view_normal_z
            .push(covered.iter().map(|pixel| pixel[2]).sum::<f32>() / covered.len() as f32);
    }
    // This is framebuffer readback only, never producer vertices or counts.
    // Opposite visible hemispheres rule out accidentally sharing one camera's
    // frame uniform, even if both independently sized targets have coverage.
    assert!(
        view_normal_z[0] * view_normal_z[1] < -0.04,
        "opposite cameras must raster opposite world-normal hemispheres: {view_normal_z:?}"
    );
    assert!(
        weak.upgrade().is_some(),
        "completed caller packet still owns its publication"
    );
    drop(packet);
    assert!(
        weak.upgrade().is_none(),
        "completion plus last packet drop retires the creating owner"
    );
    for (_, target) in locals {
        target.destroy(device.as_ref());
    }
    output.destroy(device.as_ref());
}
