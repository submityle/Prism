// Included in lighting::radiance_tests to reuse its verified scene fixtures.
// Constructors and checked replacements must retain explicit Arc ownership or
// the exact Native camera request without synthesizing a different producer.
#[test]
fn trace_scene_retains_explicit_and_native_receiver_footprint_producers() {
    let bvh = one_triangle_bvh();
    let derivatives: Arc<[Option<SurfaceRayGenDifferential>]> = Arc::from([
        Some(SurfaceRayGenDifferential {
            position_derivatives: [[0.25, 0.0, 0.0], [0.0, -0.5, 0.0]],
            normal_derivatives: [[0.0; 3]; 2],
        }),
        None,
    ]);
    let explicit = LightingReceiverFootprints::Explicit(Arc::clone(&derivatives));
    let make_input = |producer| {
        LightingTraceSceneInput::new(
            Arc::clone(&bvh),
            vec![101, 102],
            producer,
            1,
            0.001,
            10.0,
            Arc::from([LightingTriangleRadiance {
                primitive_id: 19,
                rgb: [1.0; 3],
            }]),
            1,
        )
    };
    let input = make_input(explicit.clone());
    let LightingReceiverFootprints::Explicit(retained) = &input.receiver_footprints else {
        panic!("constructor must retain the explicit producer");
    };
    assert!(Arc::ptr_eq(retained, &derivatives));
    let camera = Entity::from_bits(1_u64 << 32).unwrap();
    for reference_camera in [None, Some(camera)] {
        let producer = LightingReceiverFootprints::NativeView { reference_camera };
        assert_eq!(make_input(producer.clone()).receiver_footprints, producer);
        let replaced = input
            .clone()
            .with_receiver_footprints(producer.clone())
            .unwrap();
        assert_eq!(replaced.receiver_footprints, producer);
        assert_eq!(replaced.surface_ids, input.surface_ids);
        let restored = replaced.with_receiver_footprints(explicit.clone()).unwrap();
        let LightingReceiverFootprints::Explicit(retained) = &restored.receiver_footprints else {
            panic!("checked replacement must retain the explicit producer");
        };
        assert!(Arc::ptr_eq(retained, &derivatives));
    }
    assert_eq!(input.receiver_footprints, explicit);
}
