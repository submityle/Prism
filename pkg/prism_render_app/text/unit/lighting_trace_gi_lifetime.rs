//! Completed trace slots must release atlas slice leases without losing warm uploads.
use super::super::{upload_state::TraceUploadState, ResidentBuffer};
use crate::{NativeMaterialVt, NativeVtConfig};
use prism_render_driver::{self as rhi, RenderDevice};
use prism_render_runtime::RenderRuntime;
use std::sync::Arc;

#[test]
fn idle_trace_slot_releases_vt_slice_only_after_its_last_reader_retires() {
    let runtime = RenderRuntime::headless(
        prism_render_driver_null::NullInstance::new(),
        rhi::Extent3d::new_2d(4, 4),
    )
    .unwrap();
    let device = runtime.device_handle();
    let baseline = device.live_resource_count();
    let mut owner = NativeMaterialVt::new(
        &runtime,
        NativeVtConfig {
            page_size: 2,
            gutter_px: 1,
            tiles_per_row: 2,
            atlas_layers: 1,
            max_entries: 4,
            ..NativeVtConfig::default()
        },
    )
    .unwrap();
    // Match Native startup: construction alone has no published binding.
    owner.activate_empty();
    let binding = owner.active_binding(&runtime).unwrap().unwrap();
    let lease = binding.frame_lease(1);
    let weak = Arc::downgrade(&lease.external_owner());
    drop(binding);
    drop(owner);
    let erased: Arc<dyn RenderDevice + Send + Sync> = device.clone();
    let mut slot = TraceUploadState::new(erased);
    slot.evaluator_vt_leases = Some(lease);
    let upload = device.create_buffer(&rhi::BufferDescriptor::new(64, rhi::BufferUsages::STORAGE));
    slot.rays = Some(ResidentBuffer {
        id: upload,
        capacity_bytes: 64,
    });
    let reader = slot.seal.clone();
    slot.clear_idle_scene_pins();
    assert!(
        weak.upgrade().is_some(),
        "a recorder/graph/readback reader still pins this slice"
    );
    assert!(slot.evaluator_vt_leases.is_some());
    drop(reader);
    slot.clear_idle_scene_pins();
    assert!(
        weak.upgrade().is_none(),
        "a warm upload recipe cannot pin an idle atlas slice"
    );
    assert!(slot.evaluator_vt_leases.is_none());
    assert_eq!(
        slot.rays.unwrap().id,
        upload,
        "keep the reusable upload allocation"
    );
    assert_eq!(device.live_resource_count(), baseline + 1);
    drop(slot);
    assert_eq!(device.live_resource_count(), baseline);
}
