//! CPU regressions for main-world image ownership through Native extraction.
//! The schedule calls production reconcile; GPU acceptance lives with the
//! default main-frame integration fixture.

use std::sync::Arc;

use prism_asset::{AssetId, AssetIndex, Assets};
use prism_ecs::{schedule::Schedule, world::World};
use prism_image::Image;
use prism_render_architecture::gpu_scene::{GpuCompletionValue, SceneMaterialHandle};
use prism_render_driver::{Extent3d, TextureFormat};
use prism_render_driver_null::NullInstance;
use prism_render_material::{
    directional_codegen::{compile_bound_directional_response_body, DirectionalOpticalTerminal},
    directional_parameters::{DirectionalParameterBlock, DirectionalParameterLayout},
    fallback_material_record, ChannelMask, ClosureSchemaId, DynamicChannels, ExecutionFamily,
    GpuMaterialTexture, MaterialExecutionTables, MaterialRecord, MaterialRegistryError,
    MaterialTextureResidencyUpdate, OpticalGraph, OpticalNode, OpticalNodeId, OpticalOp,
};
use prism_render_material_authoring::MaterialRuntimeResponse;
use prism_render_runtime::RenderRuntime;

use super::stage::NativeMaterialPublicationError;
use super::virtual_texture::NativeVtSources;
use super::{
    extract_native_vt_sources, reconcile_native_materials, NativeVtSourceStatus, RenderMaterials,
    TextureRequest,
};
use crate::visibility::{MaterialPublicationError, PrismRenderScene};
use crate::{
    extract_native_scene, runtime_resource::RenderRuntimeResource, ExtractedNativeMaterials,
    RenderAppConfig, SceneRegistry,
};

fn image_id(index: u32) -> AssetId<Image> {
    AssetId::new(AssetIndex::from_parts(index, 1))
}

fn requests(a: AssetId<Image>, b: AssetId<Image>) -> Vec<(u32, TextureRequest)> {
    vec![(0, TextureRequest::Image(a)), (0, TextureRequest::Image(b))]
}

fn response(index: u32, revision: u32) -> (MaterialRuntimeResponse, MaterialExecutionTables) {
    let a = OpticalNodeId::new(1);
    let b = OpticalNodeId::new(2);
    let weight = OpticalNodeId::new(3);
    let root = OpticalNodeId::new(4);
    let program = OpticalGraph::new(
        vec![
            OpticalNode::new(
                a,
                OpticalOp::SurfaceClosure {
                    schema: ClosureSchemaId::new(7),
                    content_hash: 11,
                },
            ),
            OpticalNode::new(
                b,
                OpticalOp::SurfaceClosure {
                    schema: ClosureSchemaId::new(7),
                    content_hash: 22,
                },
            ),
            OpticalNode::new(weight, OpticalOp::ScalarConstant { value: 0.5 }),
            OpticalNode::new(root, OpticalOp::Mix { a, b, weight }),
        ],
        root,
    )
    .unwrap()
    .admit(Default::default())
    .unwrap();
    let layout = Arc::new(DirectionalParameterLayout::compile(&program).unwrap());
    let source = compile_bound_directional_response_body(&program, &layout).unwrap();
    let terminal = DirectionalOpticalTerminal::new(Default::default(), [1.0; 3]).unwrap();
    let mut block = DirectionalParameterBlock::new(layout, vec![terminal, terminal]).unwrap();
    block.set_texture_partition(0, &[1, 1]).unwrap();
    let mut record =
        fallback_material_record(SceneMaterialHandle::new(index, 1), u64::from(revision));
    record.optical_program = Some(program.clone());
    record.optical_parameters = Some(block);
    // Deliberately unrelated authored addresses: rendering must replace only
    // address/generation/sampler, retaining the portable VT geometry contract.
    record.textures = vec![
        GpuMaterialTexture::with_portable_atlas(91, 7, 0, 81, 8, 4, 64),
        GpuMaterialTexture::with_portable_atlas(92, 8, 0, 82, 4, 8, 64),
    ];
    let mut tables = MaterialExecutionTables::builtin();
    let optical = tables
        .register_optical_program_with_sources(program.clone(), source.clone(), None)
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
    (
        MaterialRuntimeResponse {
            record,
            optical_program: Some(program),
            optical_response_source: Some(source),
            optical_coverage_source: None,
            procedural: None,
        },
        tables,
    )
}

struct Fixture {
    main: World,
    render: World,
    reconcile: Schedule,
}

impl Fixture {
    fn new(texture_capacity: u32) -> Self {
        let mut main = World::new();
        main.insert_resource(PrismRenderScene::default());
        let mut render = World::new();
        render.insert_resource(RenderRuntimeResource::new(
            RenderRuntime::headless(NullInstance::new(), Extent3d::new_2d(1, 1)).unwrap(),
        ));
        let mut materials = RenderMaterials::new_with_builtin_execution(8);
        materials.set_texture_capacity(texture_capacity);
        render.insert_resource(materials);
        render.insert_resource(SceneRegistry::default());
        render.insert_resource(RenderAppConfig::DEFAULT);
        let mut reconcile = Schedule::new();
        reconcile.add_systems(reconcile_native_materials::<NullInstance>);
        Self {
            main,
            render,
            reconcile,
        }
    }

    fn publish(
        &mut self,
        response: MaterialRuntimeResponse,
        tables: MaterialExecutionTables,
        requests: Vec<(u32, TextureRequest)>,
    ) {
        self.main
            .resource_mut::<PrismRenderScene>()
            .publish_material_runtime_response_with_textures(
                response,
                DynamicChannels::NONE,
                tables,
                requests,
            )
            .unwrap();
    }

    fn frame(&mut self) {
        extract_native_scene::<NullInstance>(&mut self.main, &mut self.render);
        // Match the real finalizer ordering: newly reconciled image ownership
        // may first become visible to source capture on the following frame.
        extract_native_vt_sources(&mut self.main, &mut self.render);
        self.reconcile.run(&mut self.render);
    }

    fn record(&self, handle: SceneMaterialHandle) -> &MaterialRecord {
        self.render
            .resource::<RenderMaterials>()
            .registry()
            .get(handle)
            .unwrap()
    }
}

#[test]
fn two_layer_images_cross_extraction_and_preserve_metadata_and_source_ownership() {
    let mut f = Fixture::new(8);
    let mut assets = Assets::new();
    let a = assets.insert(
        Image::new(
            Extent3d::new_2d(1, 1),
            TextureFormat::Rgba8Unorm,
            vec![31; 4],
        )
        .unwrap(),
    );
    let b = assets.insert(
        Image::new(
            Extent3d::new_2d(1, 1),
            TextureFormat::Rgba8Unorm,
            vec![63; 4],
        )
        .unwrap(),
    );
    let refs = requests(a.id(), b.id());
    f.main.insert_resource(assets);
    let (response, tables) = response(1, 1);
    let authored = response.record.clone();
    // The main-frame fixture can seed metadata before its first extraction.
    // Binding images to that same record/revision is still initial adoption.
    f.main
        .resource_mut::<PrismRenderScene>()
        .publish_material_runtime_response(response.clone(), DynamicChannels::NONE, tables.clone())
        .unwrap();
    f.publish(response, tables, refs.clone());
    f.frame();
    assert_eq!(
        f.render.resource::<ExtractedNativeMaterials>().textures,
        vec![(authored.handle, refs)]
    );
    let resolved = f.record(authored.handle).clone();
    assert_ne!(resolved.textures[0].index, resolved.textures[1].index);
    for (metadata, row) in authored.textures.iter().zip(&resolved.textures) {
        let mut expected = *metadata;
        expected.index = row.index;
        expected.generation = row.generation;
        expected.sampler_index = row.sampler_index;
        assert_eq!(*row, expected);
        assert_eq!(row.sampler_index, row.index);
    }
    assert_eq!(resolved.optical_parameters, authored.optical_parameters);
    assert_eq!(
        f.render
            .resource::<SceneRegistry>()
            .material(authored.handle),
        Some(&resolved)
    );
    assert!(f
        .render
        .resource::<NativeVtSources>()
        .get(resolved.textures[0].index)
        .is_none());
    f.frame();
    let sources = f.render.resource::<NativeVtSources>();
    for (row, (image, byte)) in resolved.textures.iter().zip([(a.id(), 31), (b.id(), 63)]) {
        let source = sources.get(row.index).unwrap();
        assert_eq!(source.image(), image);
        assert_eq!(source.cpu_snapshot().unwrap().bytes(), &[byte; 4]);
    }
    assert_eq!(
        f.render
            .resource::<NativeVtSourceStatus>()
            .requested_images(),
        2
    );
    let retained = Arc::clone(sources.get(resolved.textures[0].index).unwrap());
    f.main
        .resource_mut::<PrismRenderScene>()
        .remove_material(authored.handle);
    f.frame();
    f.frame();
    assert_eq!(
        f.render
            .resource::<NativeVtSourceStatus>()
            .requested_images(),
        0
    );
    assert!(f
        .render
        .resource::<NativeVtSources>()
        .get(resolved.textures[0].index)
        .is_none());
    assert_eq!(retained.cpu_snapshot().unwrap().bytes(), &[31; 4]);
    assert_eq!(
        f.render
            .resource::<RenderMaterials>()
            .textures()
            .stats()
            .live_images,
        0
    );
}

#[test]
fn duplicate_images_and_cross_material_sharing_count_every_lease() {
    let mut f = Fixture::new(4);
    let image = image_id(40);
    for index in [1, 2] {
        let (response, tables) = response(index, 1);
        f.publish(response, tables, requests(image, image));
    }
    f.frame();
    let materials = f.render.resource::<RenderMaterials>();
    assert_eq!(materials.textures().refcount(image), 4);
    assert_eq!(materials.referenced_texture_images().len(), 1);
    let slot = materials.texture_slot(image).unwrap();
    for index in [1, 2] {
        let (authored, _) = response(index, 1);
        for (row, metadata) in f
            .record(authored.record.handle)
            .textures
            .iter()
            .zip(&authored.record.textures)
        {
            assert_eq!(
                (row.index, row.generation, row.sampler_index),
                (slot.index, slot.generation, slot.index)
            );
            let mut expected = *metadata;
            expected.index = slot.index;
            expected.generation = slot.generation;
            expected.sampler_index = slot.index;
            assert_eq!(*row, expected);
        }
    }
    f.main
        .resource_mut::<PrismRenderScene>()
        .remove_material(SceneMaterialHandle::new(1, 1));
    f.frame();
    assert_eq!(
        f.render
            .resource::<RenderMaterials>()
            .textures()
            .refcount(image),
        2
    );
    assert_eq!(
        f.render.resource::<RenderMaterials>().texture_slot(image),
        Some(slot)
    );
    f.main
        .resource_mut::<PrismRenderScene>()
        .remove_material(SceneMaterialHandle::new(2, 1));
    f.frame();
    assert_eq!(
        f.render
            .resource::<RenderMaterials>()
            .textures()
            .refcount(image),
        0
    );
}

#[test]
fn invalid_count_semantic_and_layer_metadata_preserve_entire_main_publication() {
    let mut scene = PrismRenderScene::default();
    let (old, tables) = response(1, 1);
    let refs = requests(image_id(1), image_id(2));
    scene
        .publish_material_runtime_response_with_textures(
            old.clone(),
            DynamicChannels::NONE,
            tables,
            refs.clone(),
        )
        .unwrap();
    let epochs = (scene.material_epoch(), scene.execution_epoch());
    let old_tables = scene.execution_tables().unwrap().clone();
    for fault in 0..5 {
        let (mut candidate, tables) = response(1, 2);
        let mut candidate_refs = refs.clone();
        match fault {
            0 => {
                candidate_refs.pop();
            }
            1 => {
                candidate_refs.push((0, TextureRequest::Image(image_id(3))));
            }
            2 => {
                candidate_refs[1].0 = 3;
            }
            3 => {
                candidate.record.textures[1].generation = 0;
            }
            _ => {
                candidate.record.textures[1].semantic = 10;
                candidate_refs[1].0 = 10;
            }
        }
        let error = scene
            .publish_material_runtime_response_with_textures(
                candidate,
                DynamicChannels {
                    wetness: 0.8,
                    ..DynamicChannels::NONE
                },
                tables,
                candidate_refs,
            )
            .unwrap_err();
        match fault {
            0 | 1 => assert!(matches!(
                error,
                MaterialPublicationError::TextureRequestCountMismatch { .. }
            )),
            2 => assert!(matches!(
                error,
                MaterialPublicationError::TextureRequestSemanticMismatch { row: 1, .. }
            )),
            _ => assert!(matches!(
                error,
                MaterialPublicationError::InvalidOpticalParameters(_)
            )),
        }
        assert_eq!((scene.material_epoch(), scene.execution_epoch()), epochs);
        assert_eq!(scene.material_records().next(), Some(&old.record));
        assert_eq!(
            scene.material_texture_requests(old.record.handle),
            Some(refs.as_slice())
        );
        assert_eq!(
            scene.material_dynamic_channels(old.record.handle),
            DynamicChannels::NONE
        );
        assert!(scene
            .execution_tables()
            .unwrap()
            .same_publication(&old_tables));
    }
}

#[test]
fn full_heap_and_registry_rejections_preserve_rows_leases_and_versions() {
    let mut materials = RenderMaterials::new(8);
    materials.set_texture_capacity(4);
    let (old, _) = response(1, 1);
    let image = image_id(1);
    let refs = requests(image, image);
    let live = materials
        .publish_native_record(&old.record, Some(&refs))
        .unwrap();
    let snapshot = materials.snapshot();
    let heap = materials.textures().stats();
    let version = materials.texture_binding_version();
    let (candidate, _) = response(1, 2);
    assert!(matches!(
        materials
            .publish_native_record(&candidate.record, Some(&requests(image_id(2), image_id(3)))),
        Err(NativeMaterialPublicationError::Texture(_))
    ));
    assert_eq!(materials.registry().get(old.record.handle), Some(&live));
    assert_eq!(materials.snapshot(), snapshot);
    assert_eq!(materials.textures().stats(), heap);
    assert_eq!(materials.texture_binding_version(), version);
    assert_eq!(materials.textures().refcount(image), 2);

    // Resolution can fit and still fail registry optical admission. Restore
    // the old heap and held leases in that case as well.
    let mut invalid = candidate.record;
    invalid.optical_program = None;
    assert!(matches!(
        materials.publish_native_record(&invalid, Some(&requests(image_id(2), image_id(2)))),
        Err(NativeMaterialPublicationError::Registry(
            MaterialRegistryError::InvalidOpticalParameters
        ))
    ));
    assert_eq!(materials.registry().get(old.record.handle), Some(&live));
    assert_eq!(materials.textures().stats(), heap);
    assert_eq!(materials.texture_binding_version(), version);
    assert_eq!(materials.textures().refcount(image), 2);
    assert_eq!(materials.textures().refcount(image_id(2)), 0);
    assert_eq!(
        materials
            .publish_native_record(&old.record, Some(&refs))
            .unwrap(),
        live
    );
}

#[test]
fn runtime_vt_row_refresh_accepts_same_authored_revision_and_rejects_author_edits() {
    let mut f = Fixture::new(8);
    let (response, tables) = response(1, 1);
    let authored = response.record.clone();
    let refs = requests(image_id(1), image_id(2));
    f.publish(response, tables, refs.clone());
    f.frame();
    let expected = f.record(authored.handle).textures[0];
    let mut replacement = expected;
    replacement.virtual_texture_id = expected.index;
    replacement.virtual_texture_width = 16;
    replacement.virtual_texture_height = 16;
    f.render
        .resource_mut::<RenderMaterials>()
        .registry_mut()
        .update_texture_residency(&[MaterialTextureResidencyUpdate {
            handle: authored.handle,
            expected_revision: 1,
            texture_index: 0,
            expected,
            replacement,
        }])
        .unwrap();
    assert!(f
        .main
        .resource_mut::<PrismRenderScene>()
        .set_material_dynamic_channels(
            authored.handle,
            DynamicChannels {
                wetness: 0.5,
                ..DynamicChannels::NONE
            },
        ));
    f.frame();
    assert_eq!(f.record(authored.handle).textures[0], replacement);
    let materials = f.render.resource_mut::<RenderMaterials>();
    let mut bad = authored.clone();
    bad.surface.specular_roughness = 0.7;
    assert!(matches!(
        materials.publish_native_record(&bad, Some(&refs)),
        Err(NativeMaterialPublicationError::Registry(
            MaterialRegistryError::StaleRevision {
                current: 1,
                incoming: 1
            }
        ))
    ));
    assert!(matches!(
        materials.publish_native_record(&authored, Some(&requests(image_id(2), image_id(1)))),
        Err(NativeMaterialPublicationError::Registry(
            MaterialRegistryError::StaleRevision { .. }
        ))
    ));
    assert_eq!(
        materials.registry().get(authored.handle).unwrap().textures[0],
        replacement
    );
}

#[test]
fn numeric_revisions_and_duplicate_count_changes_keep_slot_generation_stable() {
    let mut f = Fixture::new(4);
    let image = image_id(1);
    let (first, tables) = response(1, 1);
    f.publish(first.clone(), tables.clone(), requests(image, image));
    f.frame();
    let slot = f
        .render
        .resource::<RenderMaterials>()
        .texture_slot(image)
        .unwrap();
    let version = f
        .render
        .resource::<RenderMaterials>()
        .texture_binding_version();
    let expected = f.record(first.record.handle).textures[0];
    let mut runtime_row = expected;
    runtime_row.virtual_texture_id = slot.index;
    runtime_row.virtual_texture_width = 16;
    runtime_row.virtual_texture_height = 16;
    f.render
        .resource_mut::<RenderMaterials>()
        .registry_mut()
        .update_texture_residency(&[MaterialTextureResidencyUpdate {
            handle: first.record.handle,
            expected_revision: 1,
            texture_index: 0,
            expected,
            replacement: runtime_row,
        }])
        .unwrap();
    for revision in 2..6 {
        let mut next = first.clone();
        next.record.revision = revision;
        next.record.surface.specular_roughness = 0.1 * revision as f32;
        f.publish(next, tables.clone(), requests(image, image));
        f.frame();
        let materials = f.render.resource::<RenderMaterials>();
        assert_eq!(materials.texture_slot(image), Some(slot));
        assert_eq!(materials.texture_binding_version(), version);
        assert_eq!(materials.textures().refcount(image), 2);
        assert_eq!(
            materials
                .registry()
                .get(first.record.handle)
                .unwrap()
                .textures[0],
            runtime_row
        );
    }
    // A new authored VT geometry contract must take the full resolution path,
    // rather than being hidden by the previous runtime row's metadata.
    let mut edited_metadata = first.clone();
    edited_metadata.record.revision = 6;
    edited_metadata.record.textures[0].virtual_texture_width = 32;
    f.publish(edited_metadata.clone(), tables, requests(image, image));
    f.frame();
    let mut expected = edited_metadata.record.textures[0];
    expected.index = slot.index;
    expected.generation = slot.generation;
    expected.sampler_index = slot.index;
    assert_eq!(f.record(first.record.handle).textures[0], expected);
    let materials = f.render.resource_mut::<RenderMaterials>();
    materials
        .resolve_textures(1, [(0, TextureRequest::Image(image))])
        .unwrap();
    assert_eq!(materials.texture_slot(image), Some(slot));
    assert_eq!(materials.textures().refcount(image), 1);
    materials
        .resolve_textures(1, requests(image, image))
        .unwrap();
    assert_eq!(materials.texture_slot(image), Some(slot));
    assert_eq!(materials.textures().refcount(image), 2);
}

#[test]
fn ordinary_publication_and_generation_replacement_clear_image_ownership() {
    let mut f = Fixture::new(8);
    let (first, tables) = response(1, 1);
    let handle = first.record.handle;
    f.publish(
        first.clone(),
        tables.clone(),
        requests(image_id(1), image_id(2)),
    );
    f.frame();
    let mut plain = first.clone();
    plain.record.revision = 2;
    f.main
        .resource_mut::<PrismRenderScene>()
        .publish_material_runtime_response(plain, DynamicChannels::NONE, tables.clone())
        .unwrap();
    assert_eq!(
        f.main
            .resource::<PrismRenderScene>()
            .material_texture_requests(handle),
        None
    );
    f.frame();
    assert!(f
        .render
        .resource::<RenderMaterials>()
        .referenced_texture_images()
        .is_empty());
    assert_eq!(
        f.render
            .resource::<RenderMaterials>()
            .textures()
            .stats()
            .live_images,
        0
    );

    let mut next = first;
    next.record.handle.generation += 1;
    f.publish(next, tables, requests(image_id(3), image_id(4)));
    let scene = f.main.resource::<PrismRenderScene>();
    assert_eq!(scene.material_records().count(), 1);
    assert_eq!(scene.material_texture_requests(handle), None);
    f.frame();
    assert!(f
        .render
        .resource::<RenderMaterials>()
        .registry()
        .get(handle)
        .is_none());
    assert_eq!(
        f.render
            .resource::<RenderMaterials>()
            .textures()
            .stats()
            .live_images,
        0
    );
    // Complete the old generation's retirement and retry the retained snapshot
    // on a quiet extraction, without republishing from the main world.
    f.render
        .resource_mut::<RenderMaterials>()
        .registry_mut()
        .reclaim_completed(GpuCompletionValue(u64::MAX));
    f.frame();
    let next = SceneMaterialHandle::new(handle.index, handle.generation + 1);
    assert!(f
        .render
        .resource::<RenderMaterials>()
        .registry()
        .get(next)
        .is_some());
    assert_eq!(
        f.render
            .resource::<RenderMaterials>()
            .textures()
            .refcount(image_id(3)),
        1
    );
}

#[test]
fn pending_heap_pressure_retries_on_quiet_extraction() {
    let mut f = Fixture::new(4);
    let (response, tables) = response(1, 1);
    f.publish(response, tables, requests(image_id(1), image_id(1)));
    f.render
        .resource_mut::<RenderMaterials>()
        .resolve_textures(7, [(0, TextureRequest::Image(image_id(9)))])
        .unwrap();
    f.frame();
    assert!(f
        .render
        .resource::<RenderMaterials>()
        .registry()
        .get(SceneMaterialHandle::new(1, 1))
        .is_none());
    assert_eq!(
        f.render
            .resource::<RenderMaterials>()
            .textures()
            .refcount(image_id(9)),
        1
    );
    f.render
        .resource_mut::<RenderMaterials>()
        .release_textures(7);
    f.frame();
    assert!(!f.render.resource::<ExtractedNativeMaterials>().changed);
    assert_eq!(
        f.render
            .resource::<RenderMaterials>()
            .textures()
            .refcount(image_id(1)),
        2
    );
}

#[test]
fn missing_image_sources_cannot_publish_a_ready_empty_vt_or_white_direct_heap() {
    let mut app = prism_app::App::new();
    app.add_plugins(crate::PrismRenderPlugin::with_config(
        NullInstance::new(),
        RenderAppConfig::new(Extent3d::new_2d(8, 8)).with_material_capacity(8),
    ));
    app.add_plugins(crate::visibility::PrismVisibilityPlugin);
    let (response, tables) = response(1, 1);
    let handle = response.record.handle;
    app.world_mut()
        .resource_mut::<PrismRenderScene>()
        .publish_material_runtime_response_with_textures(
            response,
            DynamicChannels::NONE,
            tables,
            requests(image_id(101), image_id(102)),
        )
        .unwrap();
    for _ in 0..2 {
        app.update();
        let render = app.get_sub_app(crate::RenderApp).unwrap();
        let world = &render.world;
        assert!(world
            .resource::<RenderMaterials>()
            .registry()
            .get(handle)
            .is_some());
        assert!(
            !world
                .resource::<super::MaterialUploadStats>()
                .native_vt_ready
        );
        assert!(!world
            .resource::<super::virtual_texture::NativeVtScheduler>()
            .is_ready());
        assert!(world
            .resource::<super::NativeMaterialTextureBindings>()
            .snapshot()
            .is_none());
        assert!(!world
            .resource::<super::MaterialUploadStats>()
            .native_vt_errors
            .is_empty());
    }
}

#[test]
fn ordinary_same_record_insert_clears_main_refs_and_bumps_epoch() {
    let (response, tables) = response(1, 1);
    let mut scene = PrismRenderScene::default();
    let handle = response.record.handle;
    scene
        .publish_material_runtime_response_with_textures(
            response.clone(),
            DynamicChannels::NONE,
            tables,
            requests(image_id(1), image_id(2)),
        )
        .unwrap();
    let epoch = scene.material_epoch();
    scene.insert_material(response.record);
    assert_eq!(scene.material_texture_requests(handle), None);
    assert!(scene.material_epoch() > epoch);
}
