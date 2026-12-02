// Real fused coverage commands must survive producer removal before recording.
// Native imports every scene/material resource; the fixture owns its bare
// material/candidate/quality inputs until the actual queue has completed.
#[test]
fn hardware_native_covered_graph_outlives_trace_producer() {
    let Some(mut fixture) = CoveredGpuFixture::new(false) else {
        return;
    };
    let scene = covered_scene(
        &[
            (1.0, Boundary::Hole),
            (2.0, Boundary::Hole),
            (3.0, Boundary::Opaque),
        ],
        true,
    );
    let rays = covered_rays(129);
    let size = (rays.len() * HIT_WORDS * 4) as u64;
    let output = fixture.device.create_buffer(&BufferDescriptor::new(
        size,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC,
    ));
    fixture.buffers.push(output);
    let recorder = fixture
        .trace
        .as_mut()
        .unwrap()
        .prepare_graph_with_material_evaluator(
            &fixture.queue,
            &BorrowedPackedTraceScene::from(&scene),
            &rays,
            output,
            size,
            None,
            Some(fixture.input.clone()),
            None,
        )
        .unwrap();
    assert!(recorder.covered_scene_textures.is_some());
    let target = crate::RenderTarget::new(fixture.device.as_ref(), rhi::Extent3d::new_2d(8, 8));
    let graph = crate::frame::target_graph_with_trace(
        &target,
        &crate::RenderQueues::new(),
        &crate::DrawFunctions::new(),
        None,
        Some(recorder),
    );
    assert_eq!(graph.external_owner_count(), 2);
    // This previously destroyed pipelines, integer scene textures and buffers
    // while the graph still held only a copied set of native IDs.
    drop(fixture.trace.take());
    let recorded = graph.prepare().unwrap().record(fixture.device.as_ref());
    let (commands, _, allocations) = recorded.into_parts();
    fixture.queue.submit(&[commands]);
    allocations.mark_submitted();
    assert!(fixture.queue.wait_idle());
    let bytes = fixture.queue.read_buffer(output, size).unwrap();
    let words = bytemuck::cast_slice::<u8, u32>(&bytes);
    for row in words.chunks_exact(HIT_WORDS) {
        assert_eq!(
            row[0], 1,
            "the two holes must not hide the covered boundary"
        );
        assert_eq!(row[1], COVERED_PRIMITIVE_BASE + 2);
        assert_eq!(row[8], Boundary::Opaque.slot());
        assert!((f32::from_bits(row[2]) - 3.0).abs() < 1e-6);
    }
    allocations.release(fixture.device.as_ref());
    target.destroy(fixture.device.as_ref());
}
