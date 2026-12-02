use super::*;
use prism_render_driver_null::NullInstance;
use prism_render_runtime::RenderRuntime;

#[test]
fn two_alternating_physical_inputs_fill_both_cache_slots_before_eviction() {
    let runtime =
        RenderRuntime::headless(NullInstance::new(), rhi::Extent3d::new_2d(8, 8)).unwrap();
    let device = runtime.device_handle();
    let target = RenderTarget::new(&*device, rhi::Extent3d::new_2d(8, 8));
    let a = MaterialParameterBuffers::new_owned(device.clone(), 4, 8, 8, rhi::BufferUsages::NONE);
    let b = MaterialParameterBuffers::new_owned(device.clone(), 4, 8, 8, rhi::BufferUsages::NONE);
    let sampling = plan_samples(&[[8, 8]], 2, 0);
    let key_a = BatchKey::new(&a.snapshot().unwrap(), &[target], &sampling);
    let key_b = BatchKey::new(&b.snapshot().unwrap(), &[target], &sampling);
    let pipeline = Arc::new(Pipeline::new(device.clone(), 0));
    let mut cache = vec![Arc::new(Batch::new(
        pipeline.clone(),
        a.snapshot().unwrap(),
        key_a.clone(),
        &[target],
        &sampling,
        sampling[0].slots as usize,
    ))];
    assert_eq!(
        batch_slot(&cache, &key_b),
        BatchSlot::Allocate,
        "an idle first recipe must not be evicted while the fixed second slot is empty"
    );
    cache.push(Arc::new(Batch::new(
        pipeline,
        b.snapshot().unwrap(),
        key_b.clone(),
        &[target],
        &sampling,
        sampling[0].slots as usize,
    )));
    for _ in 0..32 {
        assert_eq!(batch_slot(&cache, &key_a), BatchSlot::Reuse(0));
        assert_eq!(batch_slot(&cache, &key_b), BatchSlot::Reuse(1));
    }
    // After a source/material publication changes, two alternating new keys
    // must replace both old idle recipes, rather than evicting slot zero on
    // every frame and retaining a permanently stale slot one.
    cache[0].last_used.store(10, Ordering::Relaxed);
    cache[1].last_used.store(4, Ordering::Relaxed);
    let mut updated = key_a.clone();
    updated.sampling[0].2 += 8;
    assert_eq!(batch_slot(&cache, &updated), BatchSlot::Replace(1));
    let submitted_a = cache[0].clone();
    let submitted_b = cache[1].clone();
    assert_eq!(batch_slot(&cache, &key_a), BatchSlot::Busy);
    assert_eq!(batch_slot(&cache, &key_b), BatchSlot::Busy);
    drop(submitted_a);
    drop(submitted_b);
    drop(cache);
    drop(a);
    drop(b);
    target.destroy(&*device);
    assert_eq!(device.live_resource_count(), 0);
}
