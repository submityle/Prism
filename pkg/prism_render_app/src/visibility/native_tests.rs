use prism_app::{App, Plugin};
use prism_ecs::entity::Entity;
use prism_math::{Aabb3, Frustum, Plane, Vec3};
use prism_render_architecture::abi::GenerationalHandle;
use prism_render_architecture::gpu_scene::{GeometryHandle, SceneMaterialHandle};
use prism_render_material::{
    directional_codegen::{
        compile_bound_directional_response_body, compile_directional_optical_response_body,
        DirectionalOpticalTerminal,
    },
    directional_parameters::{DirectionalParameterBlock, DirectionalParameterLayout},
    fallback_material_record, ChannelMask, ClosureSchemaId, DynamicChannels, ExecutionFamily,
    GpuMaterialTexture, MaterialExecutionTables, MaterialRecord, MaterialRegistry,
    MaterialRegistryError, OpticalCodegenError, OpticalGraph, OpticalNode, OpticalNodeId,
    OpticalOp,
};
use prism_render_material_authoring::MaterialRuntimeResponse;
use prism_render_visibility::{GeometryLod, GeometryLodChain};
use prism_transform::ecs::LocalBounds;
use prism_transform::{GlobalTransform, Transform};

use super::{
    MaterialPublicationError, PrismCamera, PrismFrustum, PrismRenderScene, PrismRenderable,
    PrismViewVisibility, PrismVisibilityPlugin,
};

fn handle(index: u32) -> GenerationalHandle {
    GenerationalHandle::new(index, 1)
}

fn geometry(index: u32) -> GeometryLodChain {
    GeometryLodChain {
        geometry: handle(index),
        lods: vec![GeometryLod {
            level: 0,
            screen_error: 0.0,
            resident: true,
            fallback: true,
        }],
    }
}

fn material(index: u32) -> MaterialRecord {
    fallback_material_record(handle(index), 1)
}

fn optical_terminal() -> DirectionalOpticalTerminal {
    DirectionalOpticalTerminal::new(Default::default(), [1.0; 3]).unwrap()
}

fn optical_material(content_hash: u64, node: u32) -> MaterialRecord {
    let node = OpticalNodeId::new(node);
    let program = OpticalGraph::new(
        vec![OpticalNode::new(
            node,
            OpticalOp::SurfaceClosure {
                schema: ClosureSchemaId::new(7),
                content_hash,
            },
        )],
        node,
    )
    .unwrap()
    .admit(Default::default())
    .unwrap();
    let layout = std::sync::Arc::new(DirectionalParameterLayout::compile(&program).unwrap());
    let mut parameters = DirectionalParameterBlock::new(layout, vec![optical_terminal()]).unwrap();
    parameters.set_texture_partition(1, &[1]).unwrap();
    let mut record = material(1);
    record.optical_program = Some(program);
    record.optical_parameters = Some(parameters);
    record.textures = vec![
        // Base response-mask semantics are legal outside the optical layer.
        GpuMaterialTexture::non_virtual(3, 1, 10, 0),
        GpuMaterialTexture::non_virtual(4, 1, 3, 0),
    ];
    record
}

fn optical_source(record: &MaterialRecord) -> Option<String> {
    record.optical_program.as_ref().map(|program| {
        if record.optical_parameters.is_some() {
            // Generate from the actual program, independently of the candidate
            // parameter block, so invalid fixtures still have valid bindings.
            let layout = DirectionalParameterLayout::compile(program).unwrap();
            compile_bound_directional_response_body(program, &layout).unwrap()
        } else {
            compile_directional_optical_response_body(program, &|_, _| Some(optical_terminal()))
                .unwrap()
        }
    })
}

fn register_material_optical(tables: &mut MaterialExecutionTables, record: &MaterialRecord) {
    if let Some(program) = &record.optical_program {
        let optical = tables
            .register_optical_program_with_sources(program.clone(), optical_source(record).unwrap(), None)
            .unwrap();
        let left = tables
            .binding_for_plan(&record.response_plan)
            .unwrap()
            .response_program_index;
        tables
            .register_plan_with_optical_program(
                record.response_plan.clone(),
                left,
                None,
                ExecutionFamily::FusedBuiltin,
                ChannelMask::default(),
                Some(optical),
            )
            .unwrap();
    }
}

fn material_tables(record: &MaterialRecord) -> MaterialExecutionTables {
    let mut tables = MaterialExecutionTables::builtin();
    register_material_optical(&mut tables, record);
    tables
}

fn publish_material_candidate(
    scene: &mut PrismRenderScene,
    record: MaterialRecord,
    dynamic: DynamicChannels,
    tables: MaterialExecutionTables,
    runtime_response: bool,
) -> Result<(), MaterialPublicationError> {
    if runtime_response {
        let response = MaterialRuntimeResponse {
            optical_program: record.optical_program.clone(),
            optical_response_source: optical_source(&record),
            optical_coverage_source: None,
            record,
            procedural: None,
        };
        scene
            .publish_material_runtime_response(response, dynamic, tables)
            .map(|_| ())
    } else {
        scene.publish_material_bundle(record, dynamic, tables)
    }
}

fn assert_rejected_material_preserves_publication(
    mut candidate: MaterialRecord,
    error: MaterialPublicationError,
) {
    candidate.revision = 2;
    // The render registry must reject exactly the same malformed optical data.
    let mut registry = MaterialRegistry::new(8);
    assert_eq!(
        registry.adopt_and_publish(candidate.clone()),
        Err(MaterialRegistryError::InvalidOpticalParameters)
    );
    for runtime_response in [false, true] {
        let mut app = app();
        let old = optical_material(11, 1);
        let old_tables = material_tables(&old);
        let dynamic = DynamicChannels {
            wetness: 0.25,
            snow: 0.5,
            damage: 0.75,
            dissolve: 1.0,
        };
        app.world_mut()
            .resource_mut::<PrismRenderScene>()
            .publish_material_bundle(old.clone(), dynamic, old_tables.clone())
            .unwrap();
        let camera = camera(&mut app, u32::MAX);
        let entity = renderable(&mut app, handle(7), old.handle);
        app.update();
        let scene = app.world_mut().resource_mut::<PrismRenderScene>();
        let instance = scene.handle_for(entity).unwrap();
        let old_instance = scene.scene().get(instance).cloned().unwrap();
        let epochs = (
            scene.geometry_epoch(),
            scene.material_epoch(),
            scene.execution_epoch(),
        );
        let old_materials = scene.materials.clone();
        let old_dynamic = scene.material_dynamic.clone();
        let candidate_tables = material_tables(&candidate);
        assert!(candidate_tables
            .binding_for_plan_and_optical_program(
                &candidate.response_plan,
                candidate.optical_program.as_ref(),
            )
            .is_some());
        assert!(!old_tables.same_publication(&candidate_tables));
        assert_eq!(
            publish_material_candidate(
                scene,
                candidate.clone(),
                DynamicChannels::NONE,
                candidate_tables,
                runtime_response,
            ),
            Err(error.clone()),
            "runtime_response={runtime_response}",
        );
        assert_eq!(scene.materials, old_materials);
        assert_eq!(scene.material_dynamic, old_dynamic);
        assert_eq!(
            (
                scene.geometry_epoch(),
                scene.material_epoch(),
                scene.execution_epoch()
            ),
            epochs,
        );
        assert!(scene
            .execution_tables()
            .unwrap()
            .same_publication(&old_tables));
        assert_eq!(
            scene.execution_tables().unwrap().gpu_plan_rows(),
            old_tables.gpu_plan_rows()
        );
        assert_eq!(scene.scene().get(instance), Some(&old_instance));
        assert_eq!(scene.handle_for(entity), Some(instance));
        assert_eq!(scene.instance_count(), 1);
        assert_eq!(scene.scene().live_count(), 1);
        assert_eq!(scene.view_count(), 1);
        assert!(scene.view_result(camera).is_some());
    }
}

#[test]
fn native_material_publication_rejects_foreign_optical_layout() {
    let mut record = optical_material(22, 1);
    let foreign = optical_material(11, 1);
    // Executable layout hashes may match while authored programs differ.
    assert_eq!(
        record.optical_parameters.as_ref().unwrap().layout().hash(),
        foreign.optical_parameters.as_ref().unwrap().layout().hash(),
    );
    assert_ne!(
        record.optical_program.as_ref().unwrap().hash(),
        foreign.optical_program.as_ref().unwrap().hash(),
    );
    record.optical_parameters = foreign.optical_parameters;
    assert_rejected_material_preserves_publication(
        record,
        MaterialPublicationError::OpticalParameterLayoutMismatch,
    );
}

#[test]
fn native_material_publication_rejects_renumbered_optical_nodes() {
    let original = optical_material(11, 1);
    let mut renumbered = optical_material(11, 19);
    assert_eq!(
        original.optical_program.as_ref().unwrap().hash(),
        renumbered.optical_program.as_ref().unwrap().hash(),
    );
    assert_eq!(
        original
            .optical_parameters
            .as_ref()
            .unwrap()
            .layout()
            .hash(),
        renumbered
            .optical_parameters
            .as_ref()
            .unwrap()
            .layout()
            .hash(),
    );
    renumbered.optical_parameters = original.optical_parameters;
    assert_rejected_material_preserves_publication(
        renumbered,
        MaterialPublicationError::OpticalParameterLayoutMismatch,
    );
}

#[test]
fn native_material_publication_rejects_optical_parameters_without_program() {
    let mut record = optical_material(11, 1);
    record.optical_program = None;
    assert_rejected_material_preserves_publication(
        record,
        MaterialPublicationError::OpticalParametersWithoutProgram,
    );
}

#[test]
fn native_material_publication_rejects_invalid_optical_texture_partitions() {
    let record = optical_material(11, 1);
    let mut missing = record.clone();
    missing.textures.pop();
    let mut orphaned = record.clone();
    orphaned.textures.push(record.textures[1]);
    let mut candidates = vec![missing, orphaned];
    for semantic in [8, 9, 10, 42, u32::MAX] {
        let mut invalid = record.clone();
        invalid.textures[1].semantic = semantic;
        candidates.push(invalid);
    }
    for (index, generation, sampler) in [(u32::MAX, 1, 0), (4, 0, 0), (4, 1, u32::MAX)] {
        let mut invalid = record.clone();
        invalid.textures[1] = GpuMaterialTexture::non_virtual(index, generation, 3, sampler);
        candidates.push(invalid);
    }
    for invalid in candidates {
        assert_rejected_material_preserves_publication(
            invalid,
            MaterialPublicationError::InvalidOpticalParameters(
                OpticalCodegenError::InvalidTerminalPayload,
            ),
        );
    }
}

#[test]
fn native_material_publication_accepts_static_optical_without_parameters() {
    for runtime_response in [false, true] {
        let mut scene = PrismRenderScene::default();
        let mut record = optical_material(11, 1);
        record.optical_parameters = None;
        let tables = material_tables(&record);
        let mut registry = MaterialRegistry::new(8);
        registry.adopt_and_publish(record.clone()).unwrap();
        publish_material_candidate(
            &mut scene,
            record.clone(),
            DynamicChannels::NONE,
            tables.clone(),
            runtime_response,
        )
        .unwrap();
        assert_eq!(scene.material_records().next(), Some(&record));
        assert!(scene.execution_tables().unwrap().same_publication(&tables));
        assert_eq!(scene.material_epoch(), 1);
        assert_eq!(scene.execution_epoch(), scene.material_epoch());
    }
}

#[test]
fn native_material_data_updates_preserve_execution_publication() {
    for runtime_response in [false, true] {
        let mut scene = PrismRenderScene::default();
        let record = optical_material(11, 1);
        let tables = material_tables(&record);
        scene
            .publish_material_bundle(record.clone(), DynamicChannels::NONE, tables.clone())
            .unwrap();
        let execution_epoch = scene.execution_epoch();
        assert_eq!(execution_epoch, scene.material_epoch());
        let mut updated = record.clone();
        for revision in 2..=3 {
            updated.revision = revision;
            let mut terminal = optical_terminal();
            terminal.parameters.specular_roughness = 0.2 * revision as f32;
            updated
                .optical_parameters
                .as_mut()
                .unwrap()
                .set_terminal(0, terminal)
                .unwrap();
            let dynamic = DynamicChannels {
                wetness: 0.25,
                ..DynamicChannels::NONE
            };
            let material_epoch = scene.material_epoch();
            publish_material_candidate(
                &mut scene,
                updated.clone(),
                dynamic,
                tables.clone(),
                runtime_response,
            )
            .unwrap();
            assert_eq!(scene.material_records().next(), Some(&updated));
            assert_eq!(scene.material_dynamic_channels(updated.handle), dynamic);
            assert_eq!(scene.material_epoch(), material_epoch + 1);
            assert_eq!(scene.execution_epoch(), execution_epoch);
            assert!(scene.execution_tables().unwrap().same_publication(&tables));
        }

        // An exact repeated optical registration must preserve the receipt;
        // a new authored optical program and plan must replace it.
        let mut replacement = optical_material(22, 1);
        replacement.revision = 4;
        let mut replacement_tables = tables.clone();
        register_material_optical(&mut replacement_tables, &replacement);
        assert!(!replacement_tables.same_publication(&tables));
        assert_eq!(
            replacement_tables.registered_response_wgsl(),
            tables.registered_response_wgsl(),
            "shared executable source does not imply identical table publication",
        );
        let material_epoch = scene.material_epoch();
        publish_material_candidate(
            &mut scene,
            replacement.clone(),
            DynamicChannels::NONE,
            replacement_tables.clone(),
            runtime_response,
        )
        .unwrap();
        assert_eq!(scene.material_records().next(), Some(&replacement));
        assert_eq!(scene.material_epoch(), material_epoch + 1);
        assert!(scene.execution_epoch() > execution_epoch);
        assert!(scene
            .execution_tables()
            .unwrap()
            .same_publication(&replacement_tables));
        assert!(!scene.execution_tables().unwrap().same_publication(&tables));
    }
}

#[test]
fn native_execution_table_setter_preserves_identical_publication() {
    let mut scene = PrismRenderScene::default();
    let tables = material_tables(&optical_material(11, 1));
    scene.set_execution_tables(tables.clone());
    let epoch = scene.execution_epoch();
    scene.set_execution_tables(tables.clone());
    assert_eq!(scene.execution_epoch(), epoch);
    let mut replacement = tables.clone();
    register_material_optical(&mut replacement, &optical_material(22, 1));
    assert!(!replacement.same_publication(&tables));
    scene.set_execution_tables(replacement.clone());
    assert_eq!(scene.execution_epoch(), epoch + 1);
    assert!(scene
        .execution_tables()
        .unwrap()
        .same_publication(&replacement));
    assert!(!scene.execution_tables().unwrap().same_publication(&tables));
    assert_eq!(scene.material_epoch(), 0);
}

fn frustum() -> PrismFrustum {
    PrismFrustum(Frustum::from_planes([
        Plane::new(Vec3::new(1.0, 0.0, 0.0), 10.0),
        Plane::new(Vec3::new(-1.0, 0.0, 0.0), 10.0),
        Plane::new(Vec3::new(0.0, -1.0, 0.0), 10.0),
        Plane::new(Vec3::new(0.0, 1.0, 0.0), 10.0),
        Plane::new(Vec3::new(0.0, 0.0, -1.0), -1.0),
        Plane::new(Vec3::new(0.0, 0.0, 1.0), 100.0),
    ]))
}

fn bounds() -> LocalBounds {
    LocalBounds(Aabb3::from_center_half_extents(
        Vec3::ZERO,
        Vec3::splat(1.0),
    ))
}

fn global(z: f32) -> GlobalTransform {
    GlobalTransform::from_transform(&Transform::from_xyz(0.0, 0.0, z))
}

fn app() -> App {
    let mut app = App::new();
    app.add_plugins(PrismVisibilityPlugin);
    {
        let scene = app.world_mut().resource_mut::<PrismRenderScene>();
        scene.insert_geometry(geometry(7));
        scene.insert_geometry(geometry(8));
        scene.insert_material(material(1));
        scene.insert_material(material(2));
    }
    app
}

fn camera(app: &mut App, layer_mask: u32) -> Entity {
    let mut view = PrismCamera::default();
    view.layer_mask = layer_mask;
    app.world_mut().spawn((frustum(), global(0.0), view))
}

fn renderable(app: &mut App, geometry: GeometryHandle, material: SceneMaterialHandle) -> Entity {
    app.world_mut().spawn((
        PrismRenderable::new(geometry, material),
        bounds(),
        global(-5.0),
        PrismViewVisibility::default(),
    ))
}

#[test]
fn native_cull_writes_union_and_prunes_removed_camera_history() {
    let mut app = app();
    let first_camera = camera(&mut app, 1);
    let second_camera = camera(&mut app, 2);
    let entity = renderable(&mut app, handle(7), handle(1));

    app.update();
    let scene = app.world().resource::<PrismRenderScene>();
    assert!(
        app.world()
            .get::<PrismViewVisibility>(entity)
            .unwrap()
            .visible
    );
    assert_eq!(scene.view_count(), 2);
    assert_eq!(scene.history_count(), 2);

    app.world_mut().despawn(first_camera);
    app.update();
    let scene = app.world().resource::<PrismRenderScene>();
    assert_eq!(scene.view_count(), 1);
    assert_eq!(scene.history_count(), 1);
    assert!(scene.view_result(second_camera).is_some());

    app.world_mut().despawn(second_camera);
    app.update();
    assert_eq!(app.world().resource::<PrismRenderScene>().view_count(), 0);
    assert_eq!(
        app.world().resource::<PrismRenderScene>().history_count(),
        0
    );
    assert!(
        !app.world()
            .get::<PrismViewVisibility>(entity)
            .unwrap()
            .visible
    );
}

#[test]
fn native_field_edits_reuse_handle_and_change_culling_contract() {
    let mut app = app();
    let camera = camera(&mut app, 1);
    let entity = renderable(&mut app, handle(7), handle(1));
    app.update();
    let old_handle = app
        .world()
        .resource::<PrismRenderScene>()
        .handle_for(entity)
        .unwrap();
    assert!(
        app.world()
            .get::<PrismViewVisibility>(entity)
            .unwrap()
            .visible
    );

    app.world_mut().insert(
        entity,
        PrismRenderable {
            geometry: handle(8),
            material: handle(2),
            render_layers: 2,
            flags: 1,
        },
    );
    app.update();
    let scene = app.world().resource::<PrismRenderScene>();
    assert_eq!(scene.handle_for(entity), Some(old_handle));
    assert!(
        !app.world()
            .get::<PrismViewVisibility>(entity)
            .unwrap()
            .visible
    );
    assert_eq!(
        scene
            .view_result(camera)
            .unwrap()
            .diagnostics
            .layer_rejected,
        1
    );

    app.world_mut()
        .get_mut::<PrismCamera>(camera)
        .unwrap()
        .layer_mask = 2;
    app.update();
    let result = app
        .world()
        .resource::<PrismRenderScene>()
        .view_result(camera)
        .unwrap();
    assert_eq!(result.work.len(), 1);
    assert_eq!(result.work[0].geometry, handle(8));
    assert_eq!(result.work[0].material, handle(2));
    assert!(result.work[0].pass_mask.0 & prism_render_visibility::RenderPassMask::SHADOW.0 == 0);
}

#[test]
fn native_bounds_or_global_removal_destroys_scene_instance_and_boolean() {
    let mut app = app();
    camera(&mut app, u32::MAX);
    let entity = renderable(&mut app, handle(7), handle(1));
    app.update();
    let old = app
        .world()
        .resource::<PrismRenderScene>()
        .handle_for(entity)
        .unwrap();

    app.world_mut().remove::<LocalBounds>(entity);
    app.update();
    let scene = app.world().resource::<PrismRenderScene>();
    assert_eq!(scene.handle_for(entity), None);
    assert_eq!(scene.scene().get(old), None);
    assert!(
        !app.world()
            .get::<PrismViewVisibility>(entity)
            .unwrap()
            .visible
    );

    app.world_mut().insert(entity, bounds());
    app.update();
    assert!(app
        .world()
        .resource::<PrismRenderScene>()
        .handle_for(entity)
        .is_some());
    app.world_mut().remove::<GlobalTransform>(entity);
    app.update();
    assert_eq!(
        app.world()
            .resource::<PrismRenderScene>()
            .handle_for(entity),
        None
    );
    assert!(
        !app.world()
            .get::<PrismViewVisibility>(entity)
            .unwrap()
            .visible
    );
}

#[test]
fn native_despawn_reclaims_instance_and_scene_slot() {
    let mut app = app();
    camera(&mut app, u32::MAX);
    let entity = renderable(&mut app, handle(7), handle(1));
    app.update();
    assert_eq!(
        app.world().resource::<PrismRenderScene>().instance_count(),
        1
    );

    app.world_mut().despawn(entity);
    app.update();
    let scene = app.world().resource::<PrismRenderScene>();
    assert_eq!(scene.instance_count(), 0);
    assert_eq!(scene.scene().live_count(), 0);
}

#[test]
fn native_camera_history_resets_on_epoch_and_geometry_replacement() {
    let mut app = app();
    let camera = camera(&mut app, u32::MAX);
    let entity = renderable(&mut app, handle(7), handle(1));
    app.update();
    let view = app
        .world()
        .resource::<PrismRenderScene>()
        .view_result(camera)
        .unwrap()
        .view
        .handle;
    let instance = app
        .world()
        .resource::<PrismRenderScene>()
        .handle_for(entity)
        .unwrap();
    assert_eq!(
        app.world()
            .resource::<PrismRenderScene>()
            .previous_lod(view, instance),
        Some(0)
    );

    app.world_mut()
        .get_mut::<PrismCamera>(camera)
        .unwrap()
        .history_epoch = 1;
    app.update();
    let scene = app.world().resource::<PrismRenderScene>();
    assert_eq!(
        scene.view_result(camera).unwrap().previous_history_epoch,
        Some(0)
    );
    assert_eq!(scene.previous_lod(view, instance), Some(0));

    scene_check_geometry_invalidation(&mut app, camera, entity, view, instance);
}

#[test]
fn native_geometry_epoch_tracks_replacement_and_removal() {
    let mut scene = PrismRenderScene::default();
    assert_eq!(scene.geometry_epoch(), 0);
    assert_eq!(scene.geometry_records().count(), 0);

    scene.insert_geometry(geometry(7));
    assert_eq!(scene.geometry_epoch(), 1);
    assert_eq!(scene.geometry_records().count(), 1);

    scene.insert_geometry(geometry(7));
    assert_eq!(scene.geometry_epoch(), 1);
    assert_eq!(scene.geometry_records().count(), 1);

    let mut replacement = geometry(7);
    replacement.lods[0].screen_error = 0.5;
    scene.insert_geometry(replacement.clone());
    assert_eq!(scene.geometry_epoch(), 2);
    assert_eq!(scene.geometry_records().next(), Some(&replacement));

    assert_eq!(scene.remove_geometry(handle(7)), Some(replacement));
    assert_eq!(scene.geometry_epoch(), 3);
    assert_eq!(scene.geometry_records().count(), 0);

    assert_eq!(scene.remove_geometry(handle(7)), None);
    assert_eq!(scene.geometry_epoch(), 3);
}

fn scene_check_geometry_invalidation(
    app: &mut App,
    camera: Entity,
    entity: Entity,
    view: prism_render_visibility::ViewHandle,
    instance: prism_render_architecture::gpu_scene::SceneHandle,
) {
    app.world_mut()
        .resource_mut::<PrismRenderScene>()
        .insert_geometry(geometry(7));
    assert_eq!(
        app.world()
            .resource::<PrismRenderScene>()
            .previous_lod(view, instance),
        None
    );
    app.update();
    assert_eq!(
        app.world()
            .resource::<PrismRenderScene>()
            .previous_lod(view, instance),
        Some(0)
    );
    assert!(app
        .world()
        .resource::<PrismRenderScene>()
        .view_result(camera)
        .is_some());
    assert!(
        app.world()
            .get::<PrismViewVisibility>(entity)
            .unwrap()
            .visible
    );
}
