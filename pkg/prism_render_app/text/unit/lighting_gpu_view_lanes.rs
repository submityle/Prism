use crate::lighting::{ExtractedLightingInputs, LightingDirectionalInput, LightingSurfaceInput};
use crate::lighting_gpu::{GiViewKey, LightingGpuState};
use prism_ecs::prelude::Entity;
use prism_render_architecture::lighting::contract::{GiCandidateSource, LightingPlan, RecipeId};
use prism_render_architecture::lighting::LightSceneHandle;
use prism_render_driver as rhi;
use prism_render_driver::Extent3d;
use prism_render_driver_wgpu::{require_hardware_gpu, WgpuInstance};
use prism_render_runtime::RenderRuntime;


fn camera(index: u64) -> Entity {
    Entity::from_bits((1u64 << 32) | index).unwrap()
}

/// A camera identity owns its own GI output lane on a physical GPU: two views
/// present in one frame must receive two distinct output buffers and bind
/// groups, never the frame-global one.
///
/// Window presentation selects a lane from the camera identity alone, so this
/// is the property the window path depends on; the graph-level per-view trace
/// and GI recipe is covered by `hardware_two_camera_views_trace_their_own_receivers`.
#[test]
fn physical_gpu_camera_views_own_distinct_gi_output_lanes() {
    let extent = Extent3d::new_2d(8, 8);
    let mut runtime = match RenderRuntime::headless(WgpuInstance::new(), extent) {
        Ok(runtime) => runtime,
        Err(prism_render_runtime::RenderInitError::NoAdapter) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1 but no adapter was found"
            );
            eprintln!("SKIPPED GI lane acceptance: no adapter");
            return;
        }
        Err(error) => panic!("GI lane device creation failed: {error}"),
    };
    if !matches!(
        runtime.adapter_info().device_type,
        rhi::DeviceType::IntegratedGpu | rhi::DeviceType::DiscreteGpu
    ) {
        assert!(
            !require_hardware_gpu(),
            "GI lane acceptance requires a physical GPU"
        );
        eprintln!("SKIPPED GI lane acceptance: non-hardware adapter");
        return;
    }
    let lighting = LightingGpuState::new(&mut runtime).unwrap();
    let plan = LightingPlan {
        tier: prism_render_architecture::lighting::contract::Tier::Balanced,
        recipes: vec![RecipeId::SpecializedDeterministic],
        candidate_source: GiCandidateSource::Disabled,
        partition: Default::default(),
        budget: Default::default(),
        rejected: Vec::new(),
    };
    lighting
        .prepare(
            &plan,
            &ExtractedLightingInputs {
                directional_handles: vec![LightSceneHandle::new(0, 1)],
                directionals: vec![LightingDirectionalInput {
                    direction_to_light: [0.0, 1.0, 0.0],
                    visibility: 1.0,
                    illuminance: [4.0, 2.0, 1.0],
                    _padding: 0.0,
                }],
                surfaces: vec![LightingSurfaceInput {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    albedo: [0.18, 0.32, 0.72],
                    ambient: [0.0, 0.0, 0.0],
                }],
                surface_material_indices: vec![1],
                ..Default::default()
            },
            1,
            &runtime,
        )
        .unwrap();

    let first = GiViewKey::new(camera(1), 3);
    let second = GiViewKey::new(camera(2), 3);
    lighting.prepare_view_lanes(&[first, second], &runtime);

    let a = lighting
        .pass_for_view(&plan, first)
        .expect("the first view has its own lane");
    let b = lighting
        .pass_for_view(&plan, second)
        .expect("the second view has its own lane");
    assert_ne!(
        a.gi_output, b.gi_output,
        "two camera views must not write one GI output"
    );
    assert_ne!(
        a.gi_bind_group, b.gi_bind_group,
        "each lane binds its own output"
    );

    let again = lighting
        .pass_for_view(&plan, first)
        .expect("asking again keeps the lane");
    assert_eq!(
        again.gi_output, a.gi_output,
        "a camera keeps its lane across passes"
    );
    assert!(
        lighting
            .pass_for_view(&plan, GiViewKey::new(camera(3), 3))
            .is_none(),
        "a view without a prepared lane must not fall back to the frame-global output"
    );

    // A view also owns its own GI history: reuse must never mix two cameras'
    // accumulation, and the blend must run on the shared pipeline.
    let blend_a = lighting
        .temporal_pass_for_view(first, 1)
        .expect("the first view owns a history lane");
    let blend_b = lighting
        .temporal_pass_for_view(second, 1)
        .expect("the second view owns a history lane");
    assert_ne!(
        blend_a.bind_group, blend_b.bind_group,
        "each view must blend its own history into its own output"
    );
    assert_eq!(
        blend_a.pipeline, blend_b.pipeline,
        "the blend pipeline is shared by every lane"
    );
    assert_eq!(blend_a.surfaces, 1);
    assert_eq!(
        blend_a.workgroups(),
        1,
        "one surface needs one 64-invocation workgroup"
    );
    assert_eq!(
        lighting
            .temporal_pass_for_view(first, 65)
            .expect("the lane still exists")
            .workgroups(),
        2,
        "a workgroup is 64 invocations, not 65"
    );
    assert!(
        lighting.temporal_pass_for_view(first, 0).is_none(),
        "an empty surface set records no blend at all"
    );
    assert!(
        lighting
            .temporal_pass_for_view(GiViewKey::new(camera(3), 3), 1)
            .is_none(),
        "a view without a lane must not blend against another view's history"
    );
}
