//! CPU publication tests using the real registry and dense execution catalog.

use super::*;
use crate::{DynamicChannels, MaterialExecutionTables, MaterialRegistry, MaterialRegistryError};
use prism_render_architecture::gpu_scene::GpuCompletionValue;

fn registry(count: u32) -> MaterialRegistry {
    let mut registry = MaterialRegistry::new(count);
    registry
        .install_execution_tables(&MaterialExecutionTables::builtin())
        .unwrap();
    for _ in 0..count {
        registry.allocate().unwrap();
    }
    registry.take_dirty();
    registry
}

fn publish(
    store: &mut MaterialInstanceStore,
    registry: &mut MaterialRegistry,
    requests: &[MaterialInstance],
) -> RegistryInstanceCommitReport {
    let prepared = store
        .prepare_registry(registry, requests, &Resolver::default())
        .unwrap();
    store
        .commit_registry(registry, prepared, context())
        .unwrap()
}

#[test]
fn publishes_records_channels_bindings_and_snapshots_in_one_epoch() {
    let mut store = store(true);
    let mut registry = registry(3);
    let before = registry.snapshot();
    let store_epoch = store.epoch();
    let prepared = store
        .prepare_registry(
            &registry,
            &[
                request(
                    1,
                    1,
                    vec![
                        scalar("specular_roughness", 0.2),
                        scalar("channel:damage", 0.4),
                    ],
                ),
                request(2, 5, vec![scalar("specular_roughness", 0.7)]),
            ],
            &Resolver::default(),
        )
        .unwrap();
    assert_eq!(prepared.accepted().len(), 2);
    assert!(prepared.rejected().is_empty());
    assert_eq!(registry.snapshot(), before);
    assert_eq!(store.epoch(), store_epoch);
    assert!(registry.record_at(1).is_none());
    let report = store
        .commit_registry(&mut registry, prepared, context())
        .unwrap();
    assert_eq!(report.registry.epoch, before.epoch + 1);
    assert_eq!(report.instances.epoch, store_epoch + 1);
    assert_eq!(registry.take_dirty(), vec![1, 2]);
    for snapshot in &report.instances.published {
        let handle = snapshot.record().handle;
        assert_eq!(registry.get(handle), Some(snapshot.record()));
        assert_eq!(
            registry.dynamic_channels_at(handle.index),
            snapshot.dynamic_channels()
        );
        assert_eq!(
            registry.execution_binding_at(handle.index),
            Some(snapshot.execution().unwrap().binding())
        );
        assert!(Arc::ptr_eq(store.snapshot(handle).unwrap(), snapshot));
        assert!(Arc::ptr_eq(
            registry.instance_snapshot(handle).unwrap(),
            snapshot
        ));
    }
    let (headers, _, textures) = registry.gpu_tables();
    assert_eq!(headers[1].dynamic_damage, 0.4_f32.to_bits());
    assert_eq!(textures.len(), 2);
    assert_eq!(report.instances.groups().len(), 1);
    assert!(Arc::ptr_eq(
        report.instances.published[0].execution().unwrap().tables(),
        report.instances.published[1].execution().unwrap().tables()
    ));
}

#[test]
fn isolates_registry_handle_revision_and_plan_failures() {
    let mut store = store(false);
    let mut registry = registry(4);
    let first = publish(&mut store, &mut registry, &[request(1, 1, vec![])]);
    let old = first.instances.published[0].clone();
    // A legacy publisher has a newer row than the instance store.
    let mut external = old.record().clone();
    external.revision = 10;
    registry.publish(external.clone()).unwrap();
    registry.take_dirty();
    let prepared = store
        .prepare_registry(
            &registry,
            &[
                request(1, 2, vec![]),
                request(2, 1, vec![]),
                request(99, 1, vec![]),
                request(3, 1, vec![scalar("specular_roughness", 5.0)]),
            ],
            &Resolver::default(),
        )
        .unwrap();
    assert_eq!(prepared.accepted().len(), 1);
    assert_eq!(prepared.rejected().len(), 3);
    assert!(prepared.rejected().iter().any(|rejected| {
        matches!(
            rejected.reason,
            InstanceValidationError::Registry(MaterialRegistryError::StaleRevision {
                current: 10,
                incoming: 2
            })
        ) && Arc::ptr_eq(rejected.previous.as_ref().unwrap(), &old)
    }));
    let report = store
        .commit_registry(&mut registry, prepared, context())
        .unwrap();
    assert_eq!(report.instances.published.len(), 1);
    assert_eq!(registry.get(external.handle), Some(&external));
    assert!(Arc::ptr_eq(
        store.snapshot(old.record().handle).unwrap(),
        &old
    ));
    assert_eq!(registry.take_dirty(), vec![2]);

    // Missing exact plan must not silently use a builtin fallback.
    let mut registry = MaterialRegistry::new(1);
    registry.allocate().unwrap();
    registry
        .install_execution_tables(&MaterialExecutionTables::new())
        .unwrap();
    registry.take_dirty();
    let mut store = super::store(false);
    let before = registry.snapshot();
    let epoch = store.epoch();
    let report = publish(&mut store, &mut registry, &[request(1, 1, vec![])]);
    assert!(report.instances.published.is_empty());
    assert!(matches!(
        report.instances.rejected[0].reason,
        InstanceValidationError::Registry(MaterialRegistryError::InvalidExecutionBinding)
    ));
    assert_eq!(registry.snapshot(), before);
    assert_eq!(store.epoch(), epoch);
    assert!(registry.take_dirty().is_empty());
}

#[test]
fn empty_and_rejected_batches_leave_dirty_state_and_epochs_unchanged() {
    let mut store = store(false);
    let mut registry = registry(1);
    for requests in [vec![], vec![request(99, 1, vec![])]] {
        registry.mark_all_dirty();
        let before = registry.snapshot();
        let epoch = store.epoch();
        let report = publish(&mut store, &mut registry, &requests);
        assert!(report.instances.published.is_empty());
        assert_eq!(registry.snapshot(), before);
        assert_eq!(store.epoch(), epoch);
        assert_eq!(registry.take_dirty(), vec![0]);
    }
}

#[test]
fn exact_response_program_and_optical_tuple_are_required() {
    let mut store = store(false);
    let mut registry = registry(3);
    let mut registered = descriptor(false);
    registered.reference.id.0 += 1;
    registered.graph.plan = Some(crate::ShadingPlan::Single {
        program: crate::ProgramRef::Registered(crate::ProgramId(41)),
    });
    registered.template.response_plan = registered.graph.normalize().unwrap().plan;
    let registered_ref = registered.reference;
    store
        .publish_definition(MaterialDefinition::new(registered).unwrap())
        .unwrap();

    // The response plan is present in the catalog, but this optical program
    // is not. Matching only response-plan identity would admit the wrong row.
    let mut optical = descriptor(false);
    optical.reference.id.0 += 2;
    let root = crate::OpticalNodeId::new(0);
    optical.graph.optical_graph = Some(
        crate::OpticalGraph::new(
            vec![crate::OpticalNode::new(
                root,
                crate::OpticalOp::SurfaceClosure {
                    schema: crate::ClosureSchemaId::new(1),
                    content_hash: 9,
                },
            )],
            root,
        )
        .unwrap(),
    );
    optical.template.optical_program = optical.graph.normalize().unwrap().optical_program;
    let optical_ref = optical.reference;
    store
        .publish_definition(MaterialDefinition::new(optical).unwrap())
        .unwrap();
    let mut registered_request = request(2, 1, vec![]);
    registered_request.definition = registered_ref;
    let mut optical_request = request(3, 1, vec![]);
    optical_request.definition = optical_ref;
    let prepared = store
        .prepare_registry(
            &registry,
            &[request(1, 1, vec![]), registered_request, optical_request],
            &Resolver::default(),
        )
        .unwrap();
    assert_eq!(prepared.accepted().len(), 1);
    assert_eq!(prepared.rejected().len(), 2);
    for rejected in prepared.rejected() {
        assert_eq!(
            rejected.reason,
            InstanceValidationError::Registry(MaterialRegistryError::InvalidExecutionBinding)
        );
    }
    let report = store
        .commit_registry(&mut registry, prepared, context())
        .unwrap();
    assert_eq!(report.instances.published.len(), 1);
    assert!(registry.record_at(2).is_none());
    assert!(registry.record_at(3).is_none());
    assert_eq!(registry.take_dirty(), vec![1]);
}

#[test]
fn explicit_execution_selection_checks_endpoint_package_and_permutation() {
    let tables = MaterialExecutionTables::builtin_with_mask_blends();
    let mut descriptor = descriptor(false);
    descriptor.graph.plan = Some(crate::ShadingPlan::MaskBlend {
        left: crate::ProgramRef::Builtin(crate::BuiltinProgram::Lit),
        right: crate::ProgramRef::Builtin(crate::BuiltinProgram::Npr),
        mask: crate::ResponseMaskSource::Channel("wetness".into()),
        domain: crate::BlendDomain::DirectOnly,
    });
    descriptor.template.response_plan = descriptor.graph.normalize().unwrap().plan;
    let canonical = tables
        .binding_for_plan(&descriptor.template.response_plan)
        .unwrap();
    let npr = tables
        .binding_for_plan(&crate::ShadingPlan::single_builtin(
            crate::BuiltinProgram::Npr,
        ))
        .unwrap();
    let unlit = tables
        .binding_for_plan(&crate::ShadingPlan::single_builtin(
            crate::BuiltinProgram::Unlit,
        ))
        .unwrap();
    let selected = tables
        .bind(
            canonical.shading_plan_index,
            npr.response_program_index,
            npr.package_index,
            npr.permutation_index,
        )
        .unwrap();
    let mut store = MaterialInstanceStore::new(context()).unwrap();
    store
        .publish_definition(MaterialDefinition::new(descriptor).unwrap())
        .unwrap();
    let mut registry = registry(1);
    registry.install_execution_tables(&tables).unwrap();
    let bindings = BTreeMap::from([(reference(), selected)]);
    let prepared = store
        .prepare_registry_with_bindings(
            &registry,
            &[request(1, 1, vec![])],
            &Resolver::default(),
            &bindings,
        )
        .unwrap();
    let report = store
        .commit_registry(&mut registry, prepared, context())
        .unwrap();
    assert_eq!(
        report.instances.published[0].execution().unwrap().binding(),
        selected
    );
    assert_eq!(registry.execution_binding_at(1), Some(selected));
    registry.take_dirty();
    let before = registry.snapshot();
    let epoch = store.epoch();
    let invalid_permutation = prism_render_architecture::shader_package::PermutationSpace::new([2])
        .check_index(1)
        .unwrap();
    let mut bad_program = selected;
    bad_program.response_program_index = unlit.response_program_index;
    bad_program.package_index = unlit.package_index;
    let mut bad_package = selected;
    bad_package.package_index = canonical.package_index;
    let mut bad_permutation = selected;
    bad_permutation.permutation_index = invalid_permutation;
    for selection in [
        Some(npr),
        Some(bad_program),
        Some(bad_package),
        Some(bad_permutation),
        None,
    ] {
        let bindings = selection
            .map(|selection| BTreeMap::from([(reference(), selection)]))
            .unwrap_or_default();
        let prepared = store
            .prepare_registry_with_bindings(
                &registry,
                &[request(1, 2, vec![])],
                &Resolver::default(),
                &bindings,
            )
            .unwrap();
        assert!(prepared.accepted().is_empty());
        assert_eq!(
            prepared.rejected()[0].reason,
            InstanceValidationError::Registry(MaterialRegistryError::InvalidExecutionBinding)
        );
        store
            .commit_registry(&mut registry, prepared, context())
            .unwrap();
        assert_eq!(store.epoch(), epoch);
        assert_eq!(registry.snapshot(), before);
        assert_eq!(registry.execution_binding_at(1), Some(selected));
        assert!(registry.take_dirty().is_empty());
    }
}

#[test]
fn late_binding_failure_preserves_all_registry_rows() {
    let store = store(false);
    let mut registry = registry(2);
    let prepared = store
        .prepare_registry(
            &registry,
            &[request(1, 1, vec![]), request(2, 1, vec![])],
            &Resolver::default(),
        )
        .unwrap();
    let first = prepared.accepted()[0].clone();
    let mut invalid = prepared.accepted()[1].as_ref().clone();
    invalid.execution.as_mut().unwrap().binding = registry
        .execution_tables()
        .unwrap()
        .binding_for_plan(&crate::ShadingPlan::single_builtin(
            crate::BuiltinProgram::Unlit,
        ))
        .unwrap();
    let stamp = registry.instance_publication_stamp();
    let before = registry.snapshot();
    assert_eq!(
        registry.publish_instance_snapshots(&stamp, &[first, Arc::new(invalid)]),
        Err(MaterialRegistryError::InvalidExecutionBinding)
    );
    assert_eq!(registry.snapshot(), before);
    assert!(registry.record_at(1).is_none());
    assert!(registry.record_at(2).is_none());
    assert!(registry.take_dirty().is_empty());
}

#[test]
fn unchanged_material_storage_and_catalog_are_shared_across_publications() {
    let mut store = store(true);
    let mut registry = registry(2);
    let first = publish(
        &mut store,
        &mut registry,
        &[request(1, 1, vec![]), request(2, 1, vec![])],
    );
    registry.take_dirty();
    let handle = request(2, 1, vec![]).handle;
    let untouched = registry.get(handle).unwrap().textures.as_ptr();
    let next = publish(
        &mut store,
        &mut registry,
        &[request(1, 2, vec![scalar("channel:damage", 0.5)])],
    );
    assert_eq!(registry.get(handle).unwrap().textures.as_ptr(), untouched);
    assert!(Arc::ptr_eq(
        registry.instance_snapshot(handle).unwrap(),
        &first.instances.published[1]
    ));
    assert!(Arc::ptr_eq(
        first.instances.published[0].execution().unwrap().tables(),
        next.instances.published[0].execution().unwrap().tables()
    ));
    assert_eq!(registry.take_dirty(), vec![1]);
}

#[test]
fn competing_registry_receipts_cannot_partially_publish() {
    let mut store = store(false);
    let mut registry = registry(3);
    let requests = [request(1, 1, vec![]), request(2, 1, vec![])];
    let stale = store
        .prepare_registry(&registry, &requests, &Resolver::default())
        .unwrap();
    // The CPU-only store epoch stays unchanged by this external publication.
    registry
        .publish(crate::fallback_material_record(requests[1].handle, 1))
        .unwrap();
    registry.take_dirty();
    let before = registry.snapshot();
    let epoch = store.epoch();
    assert!(matches!(
        store.commit_registry(&mut registry, stale, context()),
        Err(RegistryInstanceCommitError::Registry(
            MaterialRegistryError::StaleInstancePreparation
        ))
    ));
    assert_eq!(registry.snapshot(), before);
    assert_eq!(store.epoch(), epoch);
    assert!(registry.record_at(1).is_none());
    assert!(store.snapshot(requests[0].handle).is_none());
    assert!(registry.take_dirty().is_empty());
}

#[test]
fn same_epoch_registry_mutations_and_aba_invalidate_receipts() {
    // These operations historically do not advance MaterialSnapshot::epoch.
    for mutation in 0..8 {
        let mut store = store(false);
        let mut registry = registry(3);
        publish(&mut store, &mut registry, &[request(1, 1, vec![])]);
        registry.take_dirty();
        if mutation == 3 {
            registry.mark_all_dirty();
        }
        let prepared = store
            .prepare_registry(
                &registry,
                &[request(1, 2, vec![]), request(2, 1, vec![])],
                &Resolver::default(),
            )
            .unwrap();
        let before = registry.snapshot();
        let handle = request(1, 1, vec![]).handle;
        match mutation {
            0 => registry
                .set_dynamic_channels(
                    handle,
                    DynamicChannels {
                        damage: 0.5,
                        ..DynamicChannels::NONE
                    },
                )
                .unwrap(),
            1 => registry.clear_execution_binding(handle).unwrap(),
            2 => registry
                .install_execution_tables(&MaterialExecutionTables::builtin())
                .unwrap(),
            3 => {
                registry.take_dirty();
            }
            4 => registry.mark_all_dirty(),
            5 => registry
                .cancel_allocation(request(3, 1, vec![]).handle)
                .unwrap(),
            6 => {
                // Even changing a row and restoring its exact bytes is stale.
                registry
                    .set_dynamic_channels(
                        handle,
                        DynamicChannels {
                            damage: 0.5,
                            ..DynamicChannels::NONE
                        },
                    )
                    .unwrap();
                registry
                    .set_dynamic_channels(handle, DynamicChannels::NONE)
                    .unwrap();
            }
            _ => {
                let binding = registry.execution_binding_at(handle.index).unwrap();
                registry.clear_execution_binding(handle).unwrap();
                registry.set_execution_binding(handle, binding).unwrap();
            }
        }
        assert_eq!(registry.snapshot().epoch, before.epoch);
        let epoch = store.epoch();
        let state = registry.snapshot();
        assert!(matches!(
            store.commit_registry(&mut registry, prepared, context()),
            Err(RegistryInstanceCommitError::Registry(
                MaterialRegistryError::StaleInstancePreparation
            ))
        ));
        assert_eq!(store.epoch(), epoch);
        assert_eq!(registry.snapshot(), state);
        assert_eq!(registry.get(handle).unwrap().revision, 1);
        assert!(registry.record_at(2).is_none());
    }
}

#[test]
fn noops_and_failed_registry_writes_do_not_invalidate_receipts() {
    let mut store = store(false);
    let mut registry = registry(1);
    publish(&mut store, &mut registry, &[request(1, 1, vec![])]);
    registry.take_dirty();
    let prepared = store
        .prepare_registry(&registry, &[request(1, 2, vec![])], &Resolver::default())
        .unwrap();
    let handle = request(1, 1, vec![]).handle;
    let binding = registry.execution_binding_at(handle.index).unwrap();
    registry.set_execution_binding(handle, binding).unwrap();
    registry
        .set_dynamic_channels(handle, DynamicChannels::NONE)
        .unwrap();
    assert!(registry.take_dirty().is_empty());
    assert!(registry.allocate().is_err());
    assert!(registry
        .publish(registry.get(handle).unwrap().clone())
        .is_err());
    assert_eq!(registry.reclaim_completed(GpuCompletionValue(0)), 0);
    store
        .commit_registry(&mut registry, prepared, context())
        .unwrap();
    assert_eq!(registry.get(handle).unwrap().revision, 2);
}

#[test]
fn exhausted_retirement_invalidates_receipts_even_without_reusable_slots() {
    let mut store = store(false);
    let mut registry = MaterialRegistry::new(2);
    registry
        .install_execution_tables(&MaterialExecutionTables::builtin())
        .unwrap();
    let first = registry.allocate().unwrap();
    let exhausted = GenerationalHandle {
        index: 2,
        generation: u32::MAX,
    };
    registry
        .adopt_and_publish(crate::fallback_material_record(exhausted, 1))
        .unwrap();
    registry.retire(exhausted, GpuCompletionValue(5)).unwrap();
    registry.take_dirty();
    let mut update = request(1, 1, vec![]);
    update.handle = first;
    let prepared = store
        .prepare_registry(&registry, &[update], &Resolver::default())
        .unwrap();
    let epoch = store.epoch();
    assert_eq!(registry.reclaim_completed(GpuCompletionValue(5)), 0);
    let before = registry.snapshot();
    assert!(matches!(
        store.commit_registry(&mut registry, prepared, context()),
        Err(RegistryInstanceCommitError::Registry(
            MaterialRegistryError::StaleInstancePreparation
        ))
    ));
    assert_eq!(registry.snapshot(), before);
    assert_eq!(store.epoch(), epoch);
    assert!(registry.get(first).is_none());
    assert!(registry.take_dirty().is_empty());
}

#[test]
fn foreign_registry_and_competing_store_epoch_are_rejected() {
    let mut store = store(false);
    let mut source_registry = registry(2);
    let prepared = store
        .prepare_registry(
            &source_registry,
            &[request(1, 1, vec![])],
            &Resolver::default(),
        )
        .unwrap();
    let mut other = registry(2);
    let before = other.snapshot();
    assert!(matches!(
        store.commit_registry(&mut other, prepared, context()),
        Err(RegistryInstanceCommitError::Registry(
            MaterialRegistryError::StaleInstancePreparation
        ))
    ));
    assert_eq!(other.snapshot(), before);
    assert!(other.record_at(1).is_none());

    let stale = store
        .prepare_registry(
            &source_registry,
            &[request(1, 1, vec![])],
            &Resolver::default(),
        )
        .unwrap();
    publish(&mut store, &mut source_registry, &[request(2, 1, vec![])]);
    let before = source_registry.snapshot();
    assert!(matches!(
        store.commit_registry(&mut source_registry, stale, context()),
        Err(RegistryInstanceCommitError::Instance(
            InstanceCommitError::StalePreparation
        ))
    ));
    assert_eq!(source_registry.snapshot(), before);
    assert!(source_registry.record_at(1).is_none());
}

#[test]
fn resource_owner_context_change_rejects_every_row_before_commit() {
    let mut store = store(true);
    let mut registry = registry(2);
    let prepared = store
        .prepare_registry(
            &registry,
            &[request(1, 1, vec![]), request(2, 1, vec![])],
            &Resolver::default(),
        )
        .unwrap();
    let before = registry.snapshot();
    let epoch = store.epoch();
    assert!(matches!(
        store.commit_registry(
            &mut registry,
            prepared,
            InstanceResourceContext {
                resource_epoch: 2,
                ..context()
            }
        ),
        Err(RegistryInstanceCommitError::Instance(
            InstanceCommitError::InvalidResourceContext
        ))
    ));
    assert_eq!(registry.snapshot(), before);
    assert_eq!(store.epoch(), epoch);
    assert!(registry.record_at(1).is_none());
    assert!(registry.record_at(2).is_none());
    assert!(registry.take_dirty().is_empty());
}

#[test]
fn rejected_texture_keeps_previous_instance_and_valid_sibling_publishes() {
    let mut store = store(true);
    let mut registry = registry(2);
    let first = publish(&mut store, &mut registry, &[request(1, 1, vec![])]);
    let old = first.instances.published[0].clone();
    registry.take_dirty();
    let resolver = Resolver {
        fail_generation: Some(2),
        ..Default::default()
    };
    let update = InstanceOverride {
        field: "texture:0".into(),
        value: Some(InstanceOverrideValue::Texture(texture_ref(2))),
    };
    let prepared = store
        .prepare_registry(
            &registry,
            &[request(1, 2, vec![update]), request(2, 1, vec![])],
            &resolver,
        )
        .unwrap();
    assert_eq!(prepared.accepted().len(), 1);
    assert!(matches!(
        prepared.rejected()[0].reason,
        InstanceValidationError::Texture {
            reason: InstanceTextureError::NotResident,
            ..
        }
    ));
    let report = store
        .commit_registry(&mut registry, prepared, context())
        .unwrap();
    assert_eq!(report.instances.rejected.len(), 1);
    assert!(Arc::ptr_eq(
        registry.instance_snapshot(old.record().handle).unwrap(),
        &old
    ));
    assert_eq!(registry.take_dirty(), vec![2]);
}

#[test]
fn registry_and_old_frames_keep_texture_and_execution_catalog_alive() {
    let mut store = store(true);
    let mut registry = registry(1);
    let lease: Arc<dyn Send + Sync> = Arc::new(());
    let weak = Arc::downgrade(&lease);
    let resolver = Resolver {
        lease: lease.clone(),
        ..Default::default()
    };
    let prepared = store
        .prepare_registry(&registry, &[request(1, 1, vec![])], &resolver)
        .unwrap();
    let report = store
        .commit_registry(&mut registry, prepared, context())
        .unwrap();
    let old = report.instances.published[0].clone();
    let catalog = Arc::downgrade(old.execution().unwrap().tables());
    registry
        .install_execution_tables(&MaterialExecutionTables::builtin())
        .unwrap();
    let next = publish(
        &mut store,
        &mut registry,
        &[request(1, 2, vec![scalar("specular_roughness", 0.8)])],
    );
    assert_eq!(old.record().revision, 1);
    assert_eq!(old.record().surface.specular_roughness, 0.3);
    assert_eq!(next.instances.published[0].record().revision, 2);
    drop(report);
    drop(store);
    drop(resolver);
    drop(lease);
    assert!(weak.upgrade().is_some());
    assert!(catalog.upgrade().is_some());
    drop(old);
    assert!(weak.upgrade().is_none());
    assert!(catalog.upgrade().is_none());
    // The live registry still pins its new snapshot after all reports are gone.
    let current = Arc::downgrade(&next.instances.published[0]);
    drop(next);
    assert!(current.upgrade().is_some());
    registry
        .retire(request(1, 1, vec![]).handle, GpuCompletionValue(5))
        .unwrap();
    assert!(current.upgrade().is_none());
}
