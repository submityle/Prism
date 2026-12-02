//! CPU contracts for reusing completion-qualified immutable atlas contents.
//! Queue counters prove absence of staging writes/submissions, not GPU timing.

use super::*;
use crate::material::{TextureRequest, TextureSlotHeap};
use prism_render_material::MaterialSamplerPolicy;

fn linear_policy() -> MaterialSamplerPolicy {
    super::super::sampler::capture_sampler(&rhi::SamplerDescriptor::linear_repeat()).unwrap()
}

fn counters(f: &Fixture) -> (usize, usize, u64, usize) {
    let progress = f.runtime.queue().progress.lock().unwrap();
    (
        progress.textures.len(),
        progress.buffers.len(),
        progress.submitted,
        progress.callbacks.len(),
    )
}

fn republish(f: &mut Fixture, residency: &NativeVtResidency) -> Result<Option<u32>, NativeVtError> {
    f.vt.try_republish_sampler(&f.runtime, &f.sources, &mut f.materials, residency)
}

fn publish_initial(f: &mut Fixture, residency: &NativeVtResidency) {
    f.vt.stage(&f.runtime, &f.sources, f.materials.textures(), residency)
        .unwrap();
    assert_eq!(f.publish(), Ok(NativeVtPublish::Waiting));
    f.runtime.queue().complete();
    assert!(matches!(f.publish(), Ok(NativeVtPublish::Published { .. })));
}

struct ScheduledReuse {
    f: Fixture,
    scheduler: NativeVtScheduler,
}

impl ScheduledReuse {
    fn new() -> Self {
        let mut f = Fixture::new();
        f.materials.textures_mut().release(image_id(1));
        let rows = f
            .materials
            .resolve_textures(f.handle.index, [(11, TextureRequest::Image(image_id(1)))])
            .unwrap();
        f.slot = f.materials.texture_slot(image_id(1)).unwrap();
        let mut record = fallback_material_record(f.handle, 2);
        record.textures = rows;
        f.materials.publish(record).unwrap();
        f.sources = NativeVtSources::default();
        f.sources
            .insert(
                image_id(1),
                snapshot(f.slot.index, 4, 1, MaterialVtFormat::Rgba8Unorm),
            )
            .unwrap();
        Self {
            f,
            scheduler: NativeVtScheduler::default(),
        }
    }

    fn prepare(&mut self) -> NativeVtScheduleReport {
        self.scheduler.prepare(
            &self.f.runtime,
            &mut self.f.vt,
            &self.f.sources,
            &mut self.f.materials,
        )
    }

    fn origin(&self) -> NativeVtFeedbackOrigin {
        self.scheduler
            .feedback_origin(
                &self.f.runtime,
                &self.f.vt,
                &self.f.sources,
                &self.f.materials,
            )
            .unwrap()
    }

    fn publish(&mut self) {
        let report = self.prepare();
        assert!(
            report.staged && report.waiting && report.errors.is_empty(),
            "{report:?}"
        );
        self.f.runtime.queue().complete();
        let report = self.prepare();
        assert!(
            report.published && report.ready && report.errors.is_empty(),
            "{report:?}"
        );
    }
}

#[test]
fn native_sampler_reuse_capture_publishes_new_policy_without_touching_leased_atlas() {
    for portable in [false, true] {
        let mut f = Fixture::new();
        let residency = if portable {
            NativeVtResidency {
                pages: vec![],
                portable: vec![7],
            }
        } else {
            f.residency()
        };
        // Multiple authored entries must change in one registry transaction.
        let mut record = f.materials.registry().get(f.handle).unwrap().clone();
        record.revision += 1;
        record.textures.push(GpuMaterialTexture {
            semantic: 19,
            sampler_index: 23,
            ..record.textures[0]
        });
        f.materials.publish(record).unwrap();
        publish_initial(&mut f, &residency);
        let old_rows = f.materials.registry().get(f.handle).unwrap().clone();
        let old_source = Arc::clone(f.sources.get(7).unwrap());
        let old_generation = f.vt.publication_generation();
        let old_binding = f.binding();
        let old_frame = old_binding.frame_lease(old_generation);
        let writes = counters(&f);
        let before = f.materials.registry().snapshot();
        let replacement = Image::with_sampler(
            rhi::Extent3d::new_2d(1, 1),
            rhi::TextureFormat::Rgba8Unorm,
            vec![9; 4],
            rhi::SamplerDescriptor::linear_repeat(),
        )
        .unwrap();
        let new_source = f
            .sources
            .capture_image(image_id(1), &replacement, request(7))
            .unwrap();
        assert!(!Arc::ptr_eq(&new_source, &old_source));
        assert!(Arc::ptr_eq(&new_source.content, &old_source.content));
        assert!(!f.sources.is_current(&old_source));
        assert_eq!(republish(&mut f, &residency), Ok(Some(1)));
        assert_eq!(counters(&f), writes);
        assert_eq!(f.vt.publication_generation(), old_generation + 1);
        assert_eq!(old_frame.publication_generation(), old_generation);
        assert_eq!(old_binding.atlas_view(), f.binding().atlas_view());
        assert_eq!(old_binding.page_table(), f.binding().page_table());
        assert_eq!(old_binding.config(), f.binding().config());
        assert_eq!(f.materials.registry().snapshot().epoch, before.epoch + 1);
        let new_rows = f.materials.registry().get(f.handle).unwrap();
        assert_eq!(new_rows.revision, old_rows.revision);
        for (old, new) in old_rows.textures.iter().zip(&new_rows.textures) {
            assert_eq!(old.sampler_policy(), MaterialSamplerPolicy::DEFAULT);
            assert_eq!(new.sampler_policy(), linear_policy());
            assert_eq!(
                (old.semantic, old.sampler_index, old.generation),
                (new.semantic, new.sampler_index, new.generation)
            );
        }
        assert_eq!(old_source.sampler_policy(), MaterialSamplerPolicy::DEFAULT);
        assert_eq!(f.refresh(), Ok(0));
    }
}

#[test]
fn native_sampler_reuse_scheduler_preserves_fine_residency_and_skips_backend_uploader() {
    let mut s = ScheduledReuse::new();
    let fine = key(s.f.slot.index, 0, 0);
    let origin = s.origin();
    s.scheduler.set_feedback(origin.clone(), [fine]);
    s.publish();
    let residency = s.scheduler.plan().unwrap().residency.clone();
    assert_eq!(residency.pages.len(), 3);
    let old = s.f.binding();
    let old_generation = s.f.vt.publication_generation();
    let writes = counters(&s.f);
    let source = Arc::clone(s.f.sources.get(s.f.slot.index).unwrap());
    // A->B->A->B retains content identity but never reuses publication tokens.
    for policy in [
        linear_policy(),
        MaterialSamplerPolicy::DEFAULT,
        linear_policy(),
    ] {
        let new = s.f.sources.update_sampler(s.f.slot.index, policy).unwrap();
        assert!(Arc::ptr_eq(&new.content, &source.content));
        assert!(!Arc::ptr_eq(&new, &source));
        assert_eq!(
            s.origin(),
            origin,
            "feedback certifies exact pixels, image, slot and epoch"
        );
        let f = &mut s.f;
        let report = s.scheduler.prepare_with_uploader(
            &f.runtime,
            &mut f.vt,
            &f.sources,
            &mut f.materials,
            |_, _, _, _, _| panic!("sampler-only publication must not call any backend uploader"),
        );
        assert!(
            report.published
                && report.ready
                && report.replanned
                && !report.staged
                && !report.waiting,
            "{report:?}"
        );
        assert!(report.errors.is_empty(), "{report:?}");
        assert_eq!(report.rejected_feedback, 0);
        assert_eq!(report.refreshed_rows, 1);
        assert_eq!(s.scheduler.plan().unwrap().residency, residency);
        assert_eq!(s.f.row().sampler_policy(), policy);
        assert_eq!(counters(&s.f), writes);
        assert_eq!(s.f.binding().atlas_view(), old.atlas_view());
        let quiet = s.prepare();
        assert!(quiet.ready && !quiet.replanned && !quiet.published && !quiet.staged);
    }
    assert_eq!(s.f.vt.publication_generation(), old_generation + 3);
}

#[test]
fn native_sampler_reuse_cold_upload_completion_requires_exact_publication_even_with_shared_content()
{
    for complete_before_edit in [false, true] {
        let mut f = Fixture::new();
        let residency = f.residency();
        f.stage().unwrap();
        if complete_before_edit {
            f.runtime.queue().complete();
        }
        let old = Arc::clone(f.sources.get(7).unwrap());
        let new = f.sources.update_sampler(7, linear_policy()).unwrap();
        assert!(Arc::ptr_eq(&old.content, &new.content));
        let before = f.materials.registry().snapshot();
        let writes = counters(&f);
        assert_eq!(republish(&mut f, &residency), Ok(None));
        assert_eq!(counters(&f), writes);
        f.runtime.queue().complete();
        assert_eq!(f.publish(), Err(NativeVtError::StaleSource(7)));
        assert_eq!(f.vt.publication_generation(), 0);
        assert!(f.vt.active_binding(&f.runtime).unwrap().is_none());
        assert_eq!(f.materials.registry().snapshot(), before);
        assert_eq!(f.row().sampler_policy(), MaterialSamplerPolicy::DEFAULT);
        assert_eq!(republish(&mut f, &residency), Ok(None));
        // A stale cold upload provides no certificate for the new token.
        f.stage().unwrap();
        f.runtime.queue().complete();
        assert!(matches!(f.publish(), Ok(NativeVtPublish::Published { .. })));
        assert_eq!(f.row().sampler_policy(), linear_policy());
    }
}

#[test]
fn native_sampler_reuse_cancelled_late_completion_cannot_replace_sampler_publication() {
    let mut f = Fixture::new();
    let residency = f.residency();
    publish_initial(&mut f, &residency);
    let old_binding = f.binding();
    f.stage().unwrap();
    let stale = Arc::clone(&f.vt.pending.as_ref().unwrap().complete);
    f.sources.update_sampler(7, linear_policy()).unwrap();
    // An active certificate cannot bypass cancellation of pending old state.
    assert_eq!(republish(&mut f, &residency), Ok(None));
    assert!(f.vt.cancel());
    assert_eq!(republish(&mut f, &residency), Ok(Some(1)));
    let generation = f.vt.publication_generation();
    let writes = counters(&f);
    assert!(!stale.load(Ordering::Acquire));
    assert_eq!(f.stage(), Err(NativeVtError::SliceBusy));
    assert_eq!(counters(&f), writes);
    f.runtime.queue().complete();
    assert!(stale.load(Ordering::Acquire));
    assert_eq!(f.publish(), Ok(NativeVtPublish::Idle));
    assert_eq!(f.vt.publication_generation(), generation);
    assert_eq!(f.row().sampler_policy(), linear_policy());
    assert_eq!(f.binding().atlas_view(), old_binding.atlas_view());
}

#[test]
fn native_sampler_reuse_rejects_equal_bytes_after_removal_registry_reset_or_explicit_reinsert() {
    for replacement_kind in 0..3 {
        let mut f = Fixture::new();
        let residency = f.residency();
        publish_initial(&mut f, &residency);
        let old = Arc::clone(f.sources.get(7).unwrap());
        let payload = old.cpu_snapshot().unwrap().clone();
        match replacement_kind {
            0 => f.sources.remove_image(image_id(1)),
            1 => f.sources = NativeVtSources::default(),
            _ => (),
        }
        let replacement = f
            .sources
            .insert_with_sampler(image_id(1), payload, linear_policy())
            .unwrap();
        assert!(!Arc::ptr_eq(&replacement.content, &old.content));
        let before = f.materials.registry().snapshot();
        let generation = f.vt.publication_generation();
        let writes = counters(&f);
        assert_eq!(republish(&mut f, &residency), Ok(None));
        assert_eq!(f.materials.registry().snapshot(), before);
        assert_eq!(f.vt.publication_generation(), generation);
        assert_eq!(counters(&f), writes);
        assert_eq!(f.refresh(), Ok(1));
        assert_eq!(f.row().virtual_texture_id, NO_VIRTUAL_TEXTURE);
    }
}

#[test]
fn native_sampler_reuse_rejects_layout_residency_and_heap_changes() {
    for changed in 0..7 {
        let mut f = Fixture::new();
        let mut residency = f.residency();
        publish_initial(&mut f, &residency);
        f.sources.update_sampler(7, linear_policy()).unwrap();
        match changed {
            0 => residency.pages[0].1 += 1,
            1 => {
                residency.pages.clear();
                residency.portable.push(7);
            }
            2 => {
                residency.pages[0].0.x += 1;
            }
            3 => {
                f.materials.textures_mut().release(image_id(1));
                let slot = f.materials.textures_mut().acquire(image_id(1)).unwrap();
                assert_eq!(slot.index, f.slot.index);
                assert_ne!(slot.generation, f.slot.generation);
            }
            4 => {
                let mut replacement = TextureSlotHeap::new(8);
                let slot = replacement.acquire(image_id(1)).unwrap();
                assert_eq!(slot, f.slot);
                *f.materials.textures_mut() = replacement;
            }
            5 => {
                f.sources
                    .insert(image_id(1), snapshot(7, 4, 1, MaterialVtFormat::Rgba8Unorm))
                    .unwrap();
            }
            _ => {
                f.sources
                    .capture_image(image_id(1), &image(10), request(7))
                    .unwrap();
            }
        }
        let before = f.materials.registry().snapshot();
        let generation = f.vt.publication_generation();
        let writes = counters(&f);
        assert_eq!(republish(&mut f, &residency), Ok(None), "change {changed}");
        assert_eq!(f.materials.registry().snapshot(), before);
        assert_eq!(f.vt.publication_generation(), generation);
        assert_eq!(counters(&f), writes);
    }
}

#[test]
fn native_sampler_reuse_checks_creator_device_and_recovery_before_publication() {
    let mut f = Fixture::new();
    let residency = f.residency();
    publish_initial(&mut f, &residency);
    f.sources.update_sampler(7, linear_policy()).unwrap();
    let foreign = runtime();
    assert_eq!(
        f.vt.try_republish_sampler(&foreign, &f.sources, &mut f.materials, &residency),
        Err(NativeVtError::DeviceMismatch)
    );
    let before = f.materials.registry().snapshot();
    f.runtime
        .device_handle()
        .lost
        .store(true, Ordering::Release);
    assert_eq!(
        republish(&mut f, &residency),
        Err(NativeVtError::DeviceLost)
    );
    assert_eq!(f.materials.registry().snapshot(), before);
    f.runtime.recover_device().unwrap();
    assert_eq!(
        republish(&mut f, &residency),
        Err(NativeVtError::DeviceMismatch)
    );
    f.vt.recreate_for_device(&f.runtime).unwrap();
    assert_eq!(republish(&mut f, &residency), Ok(None));
    assert_eq!(f.refresh(), Ok(1));
    assert_eq!(f.row().virtual_texture_id, NO_VIRTUAL_TEXTURE);
}

#[test]
fn native_sampler_reuse_invalid_policy_does_not_replace_source_or_authorize_reuse() {
    let mut f = Fixture::new();
    let old = Arc::clone(f.sources.get(7).unwrap());
    let invalid = MaterialSamplerPolicy {
        flags: 1 << 31,
        ..linear_policy()
    };
    assert!(matches!(
        f.sources.update_sampler(7, invalid),
        Err(NativeVtError::InvalidSampler)
    ));
    assert!(f.sources.is_current(&old));
    let same = f.sources.update_sampler(7, old.sampler_policy()).unwrap();
    assert!(Arc::ptr_eq(&old, &same));
    f.sources.remove_image(image_id(1));
    assert!(matches!(
        f.sources.update_sampler(7, linear_policy()),
        Err(NativeVtError::MissingSource(7))
    ));
}

#[test]
fn native_sampler_reuse_mixed_sources_require_every_content_certificate_before_any_row_changes() {
    let mut f = Fixture::new();
    let second = f.materials.textures_mut().acquire(image_id(2)).unwrap();
    f.sources
        .capture_image(image_id(2), &image(17), request(8))
        .unwrap();
    let mut record = f.materials.registry().get(f.handle).unwrap().clone();
    record.revision += 1;
    record.textures.push(GpuMaterialTexture::non_virtual(
        second.index,
        second.generation,
        19,
        23,
    ));
    f.materials.publish(record).unwrap();
    let residency = NativeVtResidency {
        pages: vec![(key(7, 0, 0), 5), (key(8, 0, 0), 6)],
        portable: vec![],
    };
    publish_initial(&mut f, &residency);
    f.sources.update_sampler(7, linear_policy()).unwrap();
    // Equal bytes in a new explicit registration are a new content authority.
    let second_payload = f.sources.get(8).unwrap().cpu_snapshot().unwrap().clone();
    f.sources
        .insert_with_sampler(image_id(2), second_payload, linear_policy())
        .unwrap();
    let before = f.materials.registry().get(f.handle).unwrap().clone();
    let stamp = f.materials.registry().snapshot();
    let generation = f.vt.publication_generation();
    let writes = counters(&f);
    assert_eq!(republish(&mut f, &residency), Ok(None));
    assert_eq!(
        f.materials.registry().get(f.handle).unwrap().textures,
        before.textures
    );
    assert_eq!(f.materials.registry().snapshot(), stamp);
    assert_eq!(f.vt.publication_generation(), generation);
    assert_eq!(counters(&f), writes);
    // Normal full upload still publishes both policies in one transaction.
    publish_initial(&mut f, &residency);
    assert!(f
        .materials
        .registry()
        .get(f.handle)
        .unwrap()
        .textures
        .iter()
        .all(|row| row.sampler_policy() == linear_policy()));
}

#[test]
fn native_sampler_reuse_same_numeric_slot_in_replaced_heap_rejects_pending_completion() {
    let mut f = Fixture::new();
    f.stage().unwrap();
    let mut replacement = TextureSlotHeap::new(8);
    assert_eq!(replacement.acquire(image_id(1)).unwrap(), f.slot);
    *f.materials.textures_mut() = replacement;
    let before = f.materials.registry().snapshot();
    f.runtime.queue().complete();
    assert_eq!(f.publish(), Err(NativeVtError::StaleSlot(7)));
    assert_eq!(f.materials.registry().snapshot(), before);
    assert!(f.vt.active_binding(&f.runtime).unwrap().is_none());
}

#[test]
fn native_sampler_reuse_scheduler_cancels_obsolete_completed_cold_sampler_before_publication() {
    let mut s = ScheduledReuse::new();
    assert!(s.prepare().staged);
    s.f.runtime.queue().complete();
    let previous = Arc::clone(s.f.sources.get(s.f.slot.index).unwrap());
    let current =
        s.f.sources
            .update_sampler(s.f.slot.index, linear_policy())
            .unwrap();
    assert!(Arc::ptr_eq(&previous.content, &current.content));
    let report = s.prepare();
    assert!(
        report.staged && report.waiting && !report.published && !report.ready,
        "{report:?}"
    );
    assert!(report.errors.is_empty(), "{report:?}");
    assert_eq!(s.f.vt.publication_generation(), 0);
    s.f.runtime.queue().complete();
    let report = s.prepare();
    assert!(
        report.published && report.ready && !report.staged,
        "{report:?}"
    );
    assert_eq!(s.f.vt.publication_generation(), 1);
    assert_eq!(s.f.row().sampler_policy(), linear_policy());
}

#[test]
fn native_sampler_reuse_accepts_reordered_identical_bindings_but_never_duplicate_mappings() {
    let mut f = Fixture::new();
    f.sources
        .insert(image_id(1), snapshot(7, 4, 1, MaterialVtFormat::Rgba8Unorm))
        .unwrap();
    let mut residency = NativeVtResidency {
        pages: vec![(key(7, 0, 0), 1), (key(7, 1, 0), 4), (key(7, 2, 0), 5)],
        portable: vec![],
    };
    publish_initial(&mut f, &residency);
    let old = f.binding();
    f.sources.update_sampler(7, linear_policy()).unwrap();
    residency.pages.reverse();
    let writes = counters(&f);
    assert_eq!(republish(&mut f, &residency), Ok(Some(1)));
    assert_eq!(counters(&f), writes);
    assert_eq!(f.binding().atlas_view(), old.atlas_view());
    f.sources
        .update_sampler(7, MaterialSamplerPolicy::DEFAULT)
        .unwrap();
    residency.pages[1] = residency.pages[0];
    let before = f.materials.registry().snapshot();
    let generation = f.vt.publication_generation();
    assert_eq!(republish(&mut f, &residency), Ok(None));
    assert_eq!(f.materials.registry().snapshot(), before);
    assert_eq!(f.vt.publication_generation(), generation);
    assert_eq!(counters(&f), writes);
}
