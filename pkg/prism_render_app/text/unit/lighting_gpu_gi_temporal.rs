// GI temporal reuse on a physical GPU: the history lane must accumulate the
// frame's radiance, must saturate its weight instead of chasing the latest
// sample forever, and must restart exactly when it is invalidated.
//
// Evidence level D2. The CPU counterpart lives in
// `text/unit/gi_temporal_history.rs`; this file proves the shader implements
// the same arithmetic end to end.

use crate::lighting::{ExtractedLightingInputs, LightingDirectionalInput, LightingSurfaceInput};
use crate::lighting_gpu::{GI_HISTORY_SLOT_BYTES, GiViewKey, LightingGpuState};
use prism_ecs::prelude::Entity;
use prism_render_architecture::lighting::contract::{
    GiCandidateSource, LightingPlan, RecipeId, Tier,
};
use prism_render_architecture::lighting::LightSceneHandle;
use prism_render_driver as rhi;
use prism_render_driver::{Extent3d, RenderDevice, RenderQueue};
use prism_render_driver_wgpu::{require_hardware_gpu, WgpuInstance};
use prism_render_runtime::RenderRuntime;

fn camera(index: u64) -> Entity {
    Entity::from_bits((1u64 << 32) | index).unwrap()
}

fn plan() -> LightingPlan {
    LightingPlan {
        tier: Tier::Balanced,
        recipes: vec![RecipeId::SpecializedDeterministic],
        candidate_source: GiCandidateSource::Disabled,
        partition: Default::default(),
        budget: Default::default(),
        rejected: Vec::new(),
    }
}

/// One surface is enough to exercise the blend: the pass is per surface slot and
/// the identity of a `Disabled` candidate source is the published zero, which is
/// stable across frames.
fn surface_inputs() -> ExtractedLightingInputs {
    ExtractedLightingInputs {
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
    }
}

fn radiance_bytes(rgba: [f32; 4]) -> Vec<u8> {
    let mut words = vec![[0.0f32; 4]; crate::lighting_gpu::MAX_LIGHTING_SURFACES];
    words[0] = rgba;
    bytemuck::cast_slice(&words).to_vec()
}

fn read_buffer<I>(runtime: &RenderRuntime<I>, buffer: rhi::BufferId, size: u64) -> Vec<u8>
where
    I: rhi::Instance + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: rhi::FrameSync,
{
    let mut ticket = runtime
        .queue()
        .request_buffer_readback(
            &[rhi::BufferReadbackRange {
                buffer,
                offset: 0,
                size,
            }],
            size,
        )
        .expect("the history lane is readable");
    assert!(runtime.wait_idle(), "the readback completes on the GPU");
    let mut ranges = ticket.try_complete().expect("readback ticket").expect("readback result");
    assert_eq!(ranges.len(), 1, "one range in, one range out");
    ranges.pop().expect("one range")
}

fn dispatch_blend<I>(lighting: &LightingGpuState<I>, view: GiViewKey, runtime: &RenderRuntime<I>)
where
    I: rhi::Instance + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: rhi::FrameSync,
{
    let pass = lighting
        .temporal_pass_for_view(view, 1)
        .expect("the view owns a temporal lane");
    let mut encoder = rhi::CommandEncoder::new();
    encoder.push_compute_pass(
        Some("prism-test-gi-temporal".into()),
        vec![
            rhi::ComputeCommand::SetPipeline(pass.pipeline),
            rhi::ComputeCommand::SetBindGroup {
                index: 0,
                bind_group: pass.bind_group,
                dynamic_offsets: Vec::new(),
            },
            rhi::ComputeCommand::Dispatch {
                x: pass.workgroups(),
                y: 1,
                z: 1,
            },
        ],
    );
    runtime.queue().submit(&[encoder.finish()]);
    assert!(runtime.wait_idle(), "the blend completes on the GPU");
}

fn history_radiance(bytes: &[u8]) -> [f32; 3] {
    let slot = &bytes[..GI_HISTORY_SLOT_BYTES as usize];
    let radiance: [f32; 4] = bytemuck::pod_read_unaligned(&slot[..16]);
    [radiance[0], radiance[1], radiance[2]]
}

fn history_samples(bytes: &[u8]) -> (u32, u32) {
    let slot = &bytes[..GI_HISTORY_SLOT_BYTES as usize];
    let samples = u32::from_le_bytes(slot[24..28].try_into().expect("sample word"));
    let valid = u32::from_le_bytes(slot[28..32].try_into().expect("valid word"));
    (samples, valid)
}

fn assert_close(actual: [f32; 3], expected: [f32; 3], context: &str) {
    for axis in 0..3 {
        assert!(
            (actual[axis] - expected[axis]).abs() <= 1.0e-6,
            "{context}: axis {axis} was {} but should be {} (all: {actual:?} vs {expected:?})",
            actual[axis],
            expected[axis]
        );
    }
}

#[test]
fn physical_gpu_gi_temporal_lane_accumulates_saturates_and_restarts() {
    let extent = Extent3d::new_2d(8, 8);
    let mut runtime = match RenderRuntime::headless(WgpuInstance::new(), extent) {
        Ok(runtime) => runtime,
        Err(prism_render_runtime::RenderInitError::NoAdapter) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1 but no adapter was found"
            );
            eprintln!("SKIPPED GI temporal acceptance: no adapter");
            return;
        }
        Err(error) => panic!("GI temporal device creation failed: {error}"),
    };
    if !matches!(
        runtime.adapter_info().device_type,
        rhi::DeviceType::IntegratedGpu | rhi::DeviceType::DiscreteGpu
    ) {
        assert!(
            !require_hardware_gpu(),
            "GI temporal acceptance requires a physical GPU"
        );
        eprintln!("SKIPPED GI temporal acceptance: non-hardware adapter");
        return;
    }
    let lighting = LightingGpuState::new(&mut runtime).unwrap();
    lighting
        .prepare(&plan(), &surface_inputs(), 1, &runtime)
        .unwrap();
    let view = GiViewKey::new(camera(1), 7);
    lighting.prepare_view_lanes(&[view], &runtime);
    let pass = lighting
        .temporal_pass_for_view(view, 1)
        .expect("the view owns a temporal lane");

    // First frame: history is empty, so the blend must pass radiance through
    // unchanged rather than fade toward the zeroed history.
    let first = [1.0f32, 2.0, 4.0, 1.0];
    let lane_output = lighting
        .pass_for_view(&plan(), view)
        .expect("the view owns an output lane")
        .gi_output;
    runtime.queue().write_buffer(
        lane_output,
        0,
        &radiance_bytes(first),
    );
    dispatch_blend(&lighting, view, &runtime);
    let output = read_buffer(&runtime, lane_output, 64);
    let output_radiance: [f32; 4] = bytemuck::pod_read_unaligned(&output[..16]);
    assert_close(
        [output_radiance[0], output_radiance[1], output_radiance[2]],
        [first[0], first[1], first[2]],
        "a fresh lane must pass the first sample through",
    );
    let history = read_buffer(&runtime, pass.history, GI_HISTORY_SLOT_BYTES);
    assert_close(
        history_radiance(&history),
        [first[0], first[1], first[2]],
        "history records the first sample",
    );
    assert_eq!(
        history_samples(&history),
        (1, 1),
        "one sample, and the slot is marked valid"
    );

    // Second frame: the weight is n/(n+1) = 1/2, so the output is the mean.
    let second = [3.0f32, 6.0, 12.0, 1.0];
    runtime
        .queue()
        .write_buffer(lane_output, 0, &radiance_bytes(second));
    dispatch_blend(&lighting, view, &runtime);
    let output = read_buffer(&runtime, lane_output, 64);
    let output_radiance: [f32; 4] = bytemuck::pod_read_unaligned(&output[..16]);
    assert_close(
        [output_radiance[0], output_radiance[1], output_radiance[2]],
        [2.0, 4.0, 8.0],
        "the second sample carries half the weight",
    );
    let history = read_buffer(&runtime, pass.history, GI_HISTORY_SLOT_BYTES);
    assert_close(
        history_radiance(&history),
        [2.0, 4.0, 8.0],
        "history keeps the blended radiance",
    );
    assert_eq!(
        history_samples(&history).0,
        2,
        "the sample counter advances once per blended frame"
    );

    // Invalidation: the next blend must restart from the current frame exactly,
    // never a fraction of the stale radiance.
    lighting.invalidate_gi_history(&[view], &runtime);
    assert!(runtime.wait_idle(), "the invalidation upload lands");
    let third = [8.0f32, 8.0, 8.0, 1.0];
    runtime
        .queue()
        .write_buffer(lane_output, 0, &radiance_bytes(third));
    dispatch_blend(&lighting, view, &runtime);
    let output = read_buffer(&runtime, lane_output, 64);
    let output_radiance: [f32; 4] = bytemuck::pod_read_unaligned(&output[..16]);
    assert_close(
        [output_radiance[0], output_radiance[1], output_radiance[2]],
        [third[0], third[1], third[2]],
        "an invalidated lane restarts from the current frame",
    );
    let history = read_buffer(&runtime, pass.history, GI_HISTORY_SLOT_BYTES);
    assert_eq!(
        history_samples(&history),
        (1, 1),
        "invalidation also resets the sample counter"
    );
}

#[test]
fn physical_gpu_gi_temporal_lane_restarts_only_when_an_epoch_moves() {
    use prism_render_architecture::history::HistoryEpochs;

    let extent = Extent3d::new_2d(8, 8);
    let mut runtime = match RenderRuntime::headless(WgpuInstance::new(), extent) {
        Ok(runtime) => runtime,
        Err(prism_render_runtime::RenderInitError::NoAdapter) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1 but no adapter was found"
            );
            eprintln!("SKIPPED GI temporal epoch acceptance: no adapter");
            return;
        }
        Err(error) => panic!("GI temporal device creation failed: {error}"),
    };
    if !matches!(
        runtime.adapter_info().device_type,
        rhi::DeviceType::IntegratedGpu | rhi::DeviceType::DiscreteGpu
    ) {
        assert!(
            !require_hardware_gpu(),
            "GI temporal epoch acceptance requires a physical GPU"
        );
        eprintln!("SKIPPED GI temporal epoch acceptance: non-hardware adapter");
        return;
    }
    let lighting = LightingGpuState::new(&mut runtime).unwrap();
    lighting
        .prepare(&plan(), &surface_inputs(), 1, &runtime)
        .unwrap();
    let view = GiViewKey::new(camera(2), 11);
    lighting.prepare_view_lanes(&[view], &runtime);
    let pass = lighting
        .temporal_pass_for_view(view, 1)
        .expect("the view owns a temporal lane");
    let lane_output = lighting
        .pass_for_view(&plan(), view)
        .expect("the view owns an output lane")
        .gi_output;

    let lighting_epoch_1 = HistoryEpochs {
        lighting: 1,
        ..HistoryEpochs::ZERO
    };
    let blend = |radiance: [f32; 4]| {
        runtime
            .queue()
            .write_buffer(lane_output, 0, &radiance_bytes(radiance));
        dispatch_blend(&lighting, view, &runtime);
        let output = read_buffer(&runtime, lane_output, 16);
        let rgba: [f32; 4] = bytemuck::pod_read_unaligned(&output[..16]);
        [rgba[0], rgba[1], rgba[2]]
    };

    // Stamp the epoch before the first blend: the lane is created under the
    // all-zero epoch, so the very first reconcile is expected to zero it (the
    // history is already zero) and adopt the frame's epochs.
    lighting.reconcile_gi_history_epochs(&[view], lighting_epoch_1, &runtime);
    assert!(runtime.wait_idle(), "the epoch stamp lands");
    assert!(lighting
        .temporal_pass_for_view(view, 1)
        .is_some_and(|lane| lane.history == pass.history));
    assert_close(
        blend([1.0, 2.0, 4.0, 1.0]),
        [1.0, 2.0, 4.0],
        "the fresh lane starts from its first sample",
    );
    assert_close(
        blend([3.0, 6.0, 12.0, 1.0]),
        [2.0, 4.0, 8.0],
        "the lane accumulates within one epoch",
    );
    let history = read_buffer(&runtime, pass.history, GI_HISTORY_SLOT_BYTES);
    assert_eq!(
        history_samples(&history).0,
        2,
        "two frames accumulated under one epoch"
    );

    // Same epochs again: nothing may be thrown away, so a third frame keeps the
    // 1/2 weight instead of restarting.
    lighting.reconcile_gi_history_epochs(&[view], lighting_epoch_1, &runtime);
    assert!(runtime.wait_idle(), "the repeat stamp lands");
    let weight = 2.0f32 / 3.0;
    let mut expected = [0.0f32; 3];
    for axis in 0..3 {
        expected[axis] = [2.0f32, 4.0, 8.0][axis] * weight + 4.0 * (1.0 - weight);
    }
    assert_close(
        blend([4.0, 4.0, 4.0, 1.0]),
        expected,
        "an unchanged epoch keeps the accumulated history",
    );

    // A moved lighting epoch restarts the lane exactly, never partially.
    let lighting_epoch_2 = HistoryEpochs {
        lighting: 2,
        ..HistoryEpochs::ZERO
    };
    lighting.reconcile_gi_history_epochs(&[view], lighting_epoch_2, &runtime);
    assert!(runtime.wait_idle(), "the invalidation lands");
    assert_close(
        blend([8.0, 8.0, 8.0, 1.0]),
        [8.0, 8.0, 8.0],
        "a moved epoch restarts at exactly the current frame",
    );
    let history = read_buffer(&runtime, pass.history, GI_HISTORY_SLOT_BYTES);
    assert_eq!(
        history_samples(&history),
        (1, 1),
        "the restart also resets the sample counter"
    );
}
