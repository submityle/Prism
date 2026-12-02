// A reserved binding row is not evidence of a textured scene. The logical
// high-water mark must also remain paired with an immutable byte generation.
#[test]
fn material_snapshot_texture_usage_is_distinct_from_capacity_and_stays_immutable() {
    let instance = NullInstance::new();
    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .unwrap();
    let (device, queue) = instance
        .create_device(&adapter, &DeviceDescriptor::default())
        .unwrap();
    let device = Arc::new(device);
    let mut registry = MaterialRegistry::new(2);
    registry
        .install_execution_tables(&prism_render_material::MaterialExecutionTables::builtin())
        .unwrap();
    let handle = registry.allocate().unwrap();
    registry
        .publish(fallback_material_record(handle, 1))
        .unwrap();
    let mut buffers =
        MaterialParameterBuffers::new_owned(device.clone(), 2, 128, 16, BufferUsages::NONE);
    let dirty = registry.take_dirty();
    buffers.sync_registry(&*device, &queue, &registry, dirty);
    let first = buffers.snapshot().unwrap();
    assert_eq!(first.texture_capacity_rows(), 16);
    assert_eq!(first.used_texture_rows(), 0);

    let mut textured = registry.get(handle).unwrap().clone();
    textured.revision += 1;
    textured
        .textures
        .push(GpuMaterialTexture::non_virtual(0, 1, 0, 0));
    registry.publish(textured).unwrap();
    let dirty = registry.take_dirty();
    buffers.sync_registry(&*device, &queue, &registry, dirty);
    let second = buffers.snapshot().unwrap();
    assert_eq!(second.used_texture_rows(), 1);
    assert_eq!(second.texture_capacity_rows(), 16);
    assert_ne!(first.textures(), second.textures());
    assert_eq!(first.used_texture_rows(), 0);
    drop(buffers);
    drop(second);
    assert!(
        device.live_resource_count() > 0,
        "old snapshot retains its allocation"
    );
    drop(first);
    assert_eq!(device.live_resource_count(), 0);
}
