// Included in crate::tests to reuse its canonical trace and capability fixtures.
// Extraction admits explicit arrays and Native camera requests; only explicit
// arrays have a receiver-count invariant at this stage.
#[test]
fn lighting_candidate_availability_accepts_receiver_footprint_producer_declarations() {
    let caps = lighting_candidate_test_capabilities();
    let mut inputs = ExtractedLightingInputs::default();
    inputs.surfaces = vec![LightingSurfaceInput::default(); 2];
    let trace = lighting_candidate_test_trace_scene(inputs.surfaces.len());
    let camera = prism_ecs::prelude::Entity::from_bits(1_u64 << 32).unwrap();
    for producer in [
        LightingReceiverFootprints::Explicit(Arc::from([None, None])),
        LightingReceiverFootprints::NativeView {
            reference_camera: None,
        },
        LightingReceiverFootprints::NativeView {
            reference_camera: Some(camera),
        },
    ] {
        inputs.trace_scene = Some(trace.clone().with_receiver_footprints(producer).unwrap());
        assert_eq!(
            inputs.candidate_availability(&caps),
            GiCandidateAvailability::SoftwareBvhGpu,
            "extraction validates the producer declaration; Native view resolution happens later"
        );
    }
}
