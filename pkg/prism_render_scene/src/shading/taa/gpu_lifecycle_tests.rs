//! Queue-boundary acceptance using the production TAA systems and RHI leases.
//! Native observation handles deliberately retain no SceneRhiTexture/View lease:
//! a successful readback alone cannot prove table registrations were retired.

use super::*;
use prism_render_driver_wgpu::WgpuDevice;
use std::panic::{catch_unwind, AssertUnwindSafe};

struct HistoryLeaseProbe {
    table: Arc<WgpuDevice>,
    ids: [(rhi::TextureId, rhi::TextureViewId); 2],
    native: [(wgpu::Texture, wgpu::TextureView); 2],
}

impl HistoryLeaseProbe {
    fn capture(world: &World, entity: Entity) -> Self {
        let retained = world
            .get::<ExtractedView>(entity)
            .unwrap()
            .retained_view_entity;
        let entry = &world.resource::<TaaHistoryCache>().views[&retained];
        let table = Arc::clone(entry.slots[0].texture.device());
        for slot in &entry.slots {
            assert!(Arc::ptr_eq(&table, slot.texture.device()));
            assert!(Arc::ptr_eq(&table, slot.view.device()));
        }
        Self {
            ids: core::array::from_fn(|i| (entry.slots[i].texture.id(), entry.slots[i].view.id())),
            native: core::array::from_fn(|i| {
                (
                    table.wgpu_texture(entry.slots[i].texture.id()),
                    table.wgpu_texture_view(entry.slots[i].view.id()),
                )
            }),
            table,
        }
    }

    fn assert_live(&self) {
        for (&(texture, view), (native_texture, native_view)) in self.ids.iter().zip(&self.native) {
            assert_eq!(&self.table.wgpu_texture(texture), native_texture);
            assert_eq!(&self.table.wgpu_texture_view(view), native_view);
        }
    }

    fn assert_released(&self) {
        for &(texture, view) in &self.ids {
            // The native getters intentionally panic for a stale generation.
            // As in gpu/rhi tests, catch that documented diagnostic without
            // installing a process-global panic hook in the shared test run.
            assert!(
                catch_unwind(AssertUnwindSafe(|| self.table.wgpu_texture(texture))).is_err(),
                "retired TAA texture registration leaked: {texture:?}"
            );
            assert!(
                catch_unwind(AssertUnwindSafe(|| self.table.wgpu_texture_view(view))).is_err(),
                "retired TAA view registration leaked: {view:?}"
            );
        }
    }
}

fn refresh_history_in_current_frame(world: &mut World) {
    world.run_system_once(prepare_taa_textures).unwrap();
    world.run_system_once(prepare_taa_bind_groups).unwrap();
}

fn transition_history(
    world: &mut World,
    host: &Host,
    entity: Entity,
    transition: PendingHistoryTransition,
) -> Option<HistoryLeaseProbe> {
    match transition {
        PendingHistoryTransition::Resize => {
            world.entity_mut(entity).insert(camera(UVec2::new(7, 11)));
            prepare(world);
        }
        PendingHistoryTransition::RemoveView => {
            world.entity_mut(entity).remove::<ExtractedView>();
            prepare_history(world);
            world.run_system_once(prepare_taa_bind_groups).unwrap();
            assert!(world.get::<ViewTaa>(entity).is_none());
            assert!(world.get::<ViewTaaBindGroup>(entity).is_none());
            return None;
        }
        PendingHistoryTransition::ReplaceTable => {
            world.insert_resource(host.bridge());
            prepare(world);
        }
    }
    assert!(!world.get::<ViewTaa>(entity).unwrap().valid());
    Some(HistoryLeaseProbe::capture(world, entity))
}

fn assert_retired(world: &World, old: FabricHistoryBinding, first_live_frame: u64) {
    let history = world.resource::<SceneFabricHistory>();
    assert!(history.last_error.is_none(), "{:?}", history.last_error);
    assert_eq!(
        history
            .lifecycle
            .retired_before(old.owner, TAA_HISTORY_RESOURCE),
        Some(first_live_frame)
    );
    assert_unpublished(world, old);
}

fn retirement_before_host_submission(transition: PendingHistoryTransition) {
    let Some(host) = host_or_skip() else { return };
    let mut world = render_world(&host);
    let size = UVec2::new(13, 9);
    let entity = spawn_view(&mut world, size);
    prepare(&mut world);
    let old_output = world.get::<ViewTaa>(entity).unwrap().write_view().clone();
    let old_slots = HistoryLeaseProbe::capture(&world, entity);
    let expected_old = write_inputs(&host, &world, entity, 0);
    let old = record(&mut world, entity);
    let completion = world
        .resource::<GpuCompletionTracker>()
        .next_submission_value();

    // Replace/remove the native resources while their real resolve command
    // buffer is still in Bevy's pending list, not yet on the host queue.
    let replacement_slots = transition_history(&mut world, &host, entity, transition);
    let retirement_frame = world
        .resource::<crate::fabric_frame::RenderFabricFrame>()
        .frame();
    assert_eq!(world.resource::<PendingCommandBuffers>().len(), 1);
    assert_retirement_pending(&world, old.owner);
    old_slots.assert_live();
    if let Some(slots) = &replacement_slots {
        assert_ne!(
            world.get::<ViewTaa>(entity).unwrap().producer().owner,
            old.owner
        );
        if matches!(transition, PendingHistoryTransition::ReplaceTable) {
            assert!(!Arc::ptr_eq(&old_slots.table, &slots.table));
            assert_eq!(old_slots.table.wgpu_device(), slots.table.wgpu_device());
        }
    }

    // Polling and repeating preparation cannot release unsubmitted storage
    // or publish an encoded producer. No synthetic completion is introduced.
    world.run_system_once(poll_scene_fabric_history).unwrap();
    refresh_history_in_current_frame(&mut world);
    assert_retirement_pending(&world, old.owner);
    assert_unpublished(&world, old);
    old_slots.assert_live();
    assert_eq!(
        world
            .resource::<GpuCompletionTracker>()
            .next_submission_value(),
        completion
    );

    let replacement = replacement_slots.as_ref().map(|_| {
        let expected = write_inputs(&host, &world, entity, 1);
        let binding = record(&mut world, entity);
        (binding, expected)
    });
    assert_eq!(
        world.resource::<PendingCommandBuffers>().len(),
        1 + usize::from(replacement.is_some())
    );
    // Old and replacement production dispatches (if any) share one real
    // submit/completion token, including the old owner's retirement request.
    submit(&mut world, &host);
    host.wait();
    assert_eq!(
        world.resource::<GpuCompletionTracker>().completed_value(),
        completion
    );
    assert_unpublished(&world, old);
    assert_retirement_pending(&world, old.owner);
    old_slots.assert_live();
    assert_eq!(read_texture(&host, &old_output, size), expected_old);
    if let Some((binding, expected)) = &replacement {
        assert_unpublished(&world, *binding);
        let size = world.get::<ViewVisibilityBuffer>(entity).unwrap().size;
        assert_eq!(
            read_texture(
                &host,
                world.get::<ViewTaa>(entity).unwrap().write_view(),
                size
            ),
            *expected
        );
    }

    publish(&mut world, &host);
    assert_retired(&world, old, retirement_frame);
    // Fabric publication/retirement and physical cache reclamation are
    // distinct steps. The production prepare system owns the latter.
    old_slots.assert_live();
    refresh_history_in_current_frame(&mut world);
    assert!(world.resource::<TaaHistoryCache>().retired.is_empty());
    old_slots.assert_released();
    if let Some(slots) = &replacement_slots {
        slots.assert_live(); // old-table drops cannot remove new-table entries
    }
    assert_eq!(
        read_texture(&host, &old_output, size),
        expected_old,
        "dropping RHI registrations must not destroy retained native textures"
    );

    if let Some((binding, previous)) = replacement {
        world
            .resource::<SceneFabricHistory>()
            .lifecycle
            .validate_import(binding.owner, binding.binding)
            .unwrap();
        prepare(&mut world);
        let taa = world.get::<ViewTaa>(entity).unwrap();
        assert!(taa.valid());
        assert_eq!(taa.producer().owner, binding.owner);
        let current = write_inputs(&host, &world, entity, 2);
        let next = record(&mut world, entity);
        submit(&mut world, &host);
        assert_resolved_history(&host, &world, entity, &previous, &current);
        publish(&mut world, &host);
        world
            .resource::<SceneFabricHistory>()
            .lifecycle
            .validate_import(next.owner, next.binding)
            .unwrap();
        replacement_slots.as_ref().unwrap().assert_live();
    }
}

#[test]
fn production_taa_gpu_unsubmitted_dispatch_survives_resize_and_reclaims_ids() {
    retirement_before_host_submission(PendingHistoryTransition::Resize);
}

#[test]
fn production_taa_gpu_unsubmitted_dispatch_survives_removal_and_reclaims_ids() {
    retirement_before_host_submission(PendingHistoryTransition::RemoveView);
}

#[test]
fn production_taa_gpu_unsubmitted_dispatch_survives_table_replacement_and_reclaims_ids() {
    retirement_before_host_submission(PendingHistoryTransition::ReplaceTable);
}

fn completed_producer_cannot_retire_unmarked_replacement(transition: PendingHistoryTransition) {
    let Some(host) = host_or_skip() else { return };
    let mut world = render_world(&host);
    let size = UVec2::new(13, 9);
    let entity = spawn_view(&mut world, size);
    prepare(&mut world);
    let old_slots = HistoryLeaseProbe::capture(&world, entity);
    let expected = write_inputs(&host, &world, entity, 0);
    let old_output = world.get::<ViewTaa>(entity).unwrap().write_view().clone();
    let old = record(&mut world, entity);
    submit(&mut world, &host);
    host.wait();
    let completed_producer = world.resource::<GpuCompletionTracker>().completed_value();

    let replacement_slots = transition_history(&mut world, &host, entity, transition);
    let retirement_frame = world
        .resource::<crate::fabric_frame::RenderFabricFrame>()
        .frame();
    assert!(world.resource::<PendingCommandBuffers>().is_empty());
    assert_retirement_pending(&world, old.owner);
    // Only the old producer has a completed token. The later PrepareResources
    // retirement has not reached Finish and cannot borrow that earlier proof.
    world.run_system_once(poll_scene_fabric_history).unwrap();
    {
        let history = world.resource::<SceneFabricHistory>();
        assert!(history.last_error.is_none(), "{:?}", history.last_error);
        history
            .lifecycle
            .validate_import(old.owner, old.binding)
            .unwrap();
        assert_eq!(history.lifecycle.pending_submission_count(), 0);
        assert_eq!(history.lifecycle.pending_retirement_count(), 1);
    }
    assert_retirement_pending(&world, old.owner);
    refresh_history_in_current_frame(&mut world);
    old_slots.assert_live();
    assert_retirement_pending(&world, old.owner);
    assert_eq!(read_texture(&host, &old_output, size), expected);

    // Retirement-only Finish still needs a real later host queue boundary.
    // No replacement producer is necessary to register that callback.
    submit(&mut world, &host);
    assert_eq!(
        world
            .resource::<GpuCompletionTracker>()
            .next_submission_value()
            .0,
        completed_producer.0 + 2
    );
    assert_retirement_pending(&world, old.owner);
    host.wait();
    assert_eq!(
        world.resource::<GpuCompletionTracker>().completed_value().0,
        completed_producer.0 + 1
    );
    assert_retirement_pending(&world, old.owner);
    old_slots.assert_live();
    publish(&mut world, &host);
    assert_retired(&world, old, retirement_frame);
    old_slots.assert_live();
    refresh_history_in_current_frame(&mut world);
    old_slots.assert_released();
    assert!(world.resource::<TaaHistoryCache>().retired.is_empty());
    if let Some(slots) = replacement_slots {
        slots.assert_live();
        let replacement = resolve_fallback(&mut world, &host, entity, 1);
        assert_ne!(replacement.owner, old.owner);
        slots.assert_live();
    }
    assert_eq!(read_texture(&host, &old_output, size), expected);
}

#[test]
fn production_taa_gpu_resize_retirement_cannot_borrow_completed_producer_token() {
    completed_producer_cannot_retire_unmarked_replacement(PendingHistoryTransition::Resize);
}

#[test]
fn production_taa_gpu_removal_retirement_cannot_borrow_completed_producer_token() {
    completed_producer_cannot_retire_unmarked_replacement(PendingHistoryTransition::RemoveView);
}

#[test]
fn production_taa_gpu_table_retirement_cannot_borrow_completed_producer_token() {
    completed_producer_cannot_retire_unmarked_replacement(PendingHistoryTransition::ReplaceTable);
}

#[test]
fn production_taa_gpu_same_frame_publication_requires_history_bind_group_refresh() {
    let Some(host) = host_or_skip() else { return };
    let mut world = render_world(&host);
    let entity = spawn_view(&mut world, UVec2::new(13, 9));
    prepare(&mut world);
    let previous = write_inputs(&host, &world, entity, 0);
    let first = record(&mut world, entity);
    submit(&mut world, &host);
    host.wait();
    assert_unpublished(&world, first);

    prepare(&mut world);
    assert!(!world.get::<ViewTaa>(entity).unwrap().valid());
    let producer = world.get::<ViewTaa>(entity).unwrap().producer();
    let group = world.get::<ViewTaaBindGroup>(entity).unwrap().group().id();
    publish(&mut world, &host);
    // The same allocation/frame becomes a valid history import without any
    // input-view identity change. The fallback bind group still binds current
    // scene color at binding 1, not the now-published previous texture.
    world.run_system_once(prepare_taa_textures).unwrap();
    let taa = world.get::<ViewTaa>(entity).unwrap();
    assert!(taa.valid());
    assert_eq!(taa.producer(), producer);
    let stale = world.get::<ViewTaaBindGroup>(entity).unwrap();
    assert_eq!(stale.group().id(), group);
    assert!(!stale.matches(world.get::<ViewVisibilityBuffer>(entity).unwrap(), taa));
    assert_dispatch_rejected(&mut world, entity);

    world.run_system_once(prepare_taa_bind_groups).unwrap();
    let taa = world.get::<ViewTaa>(entity).unwrap();
    let fresh = world.get::<ViewTaaBindGroup>(entity).unwrap();
    assert!(fresh.matches(world.get::<ViewVisibilityBuffer>(entity).unwrap(), taa));
    assert_ne!(fresh.group().id(), group);
    let current = write_inputs(&host, &world, entity, 1);
    assert_eq!(record(&mut world, entity), producer);
    submit(&mut world, &host);
    assert_resolved_history(&host, &world, entity, &previous, &current);
    assert_unpublished(&world, producer);
    publish(&mut world, &host);
    world
        .resource::<SceneFabricHistory>()
        .lifecycle
        .validate_import(producer.owner, producer.binding)
        .unwrap();
}
