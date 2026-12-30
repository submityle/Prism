//! Physical-GPU readback for the scatter cull + indirect-record kernel.
//!
//! `text/unit/scatter_cull.rs` proves the ABI packs, the rules reject what they
//! should, the budgets refuse and the golden twin agrees with the host plan. It
//! cannot prove the kernel is the program that was designed: that needs a device.
//!
//! This file dispatches one real scatter batch on a hardware adapter and checks
//! four things the unit tests cannot:
//!
//! 1. the device state — both slot planes, every group-major indirect record and
//!    the survivor counter — is byte identical to the host plan and to the
//!    golden twin in `text/reference/`, so the kernel's arithmetic, its ordering
//!    and its record layout all agree with the CPU;
//! 2. two dispatches of the same batch are byte identical, which is what makes
//!    the records safe to compare against a stored golden file;
//! 3. the conservatism margin survives the device: an instance the host's exact
//!    rule rejects at `x = -102.1` is still kept by the inflated radius, and one
//!    at `x = -102.3752` is dropped, exactly as the twin says;
//! 4. a batch whose every instance is culled still produces one positional
//!    record per group with a zero instance count, so the renderer's loop shape
//!    never depends on visibility.
//!
//! The test skips cleanly when the machine has no adapter and refuses a
//! software-only adapter, because llvmpipe-style backends are allowed to differ
//! in ways no byte comparison models. `PRISM_REQUIRE_GPU=1` turns the skip into
//! a failure so a CI run cannot silently lose its device coverage.

#![cfg(feature = "gpu")]

#[path = "../reference/scatter_cull.rs"]
mod reference;

use prism_world_gpu::scatter_cull::{
    scatter_cull_plan_from_packed, scatter_cull_verdicts, GpuScatterCull, ScatterBounds,
    ScatterCullBudget, ScatterCullConfig, ScatterCullGroup, ScatterCullGroupEntry,
    ScatterCullInstance, ScatterCullPacked, ScatterCullReadback, ScatterCullRect,
    SCATTER_CULL_DEPTH_FAR, SCATTER_CULL_FLAG_OCCLUDER_RECT,
};
use prism_world_gpu::{FrustumPlane, GpuContext};

/// Returns a hardware adapter, or `None` when the machine has none.
///
/// A software adapter is refused because its arithmetic ordering is not the one
/// the byte comparison asserts. `PRISM_REQUIRE_GPU` turns the absence into a
/// failed assertion instead of a silent skip.
fn context() -> Option<GpuContext> {
    let acquired = GpuContext::try_headless_with_limits(wgpu::Limits {
        max_storage_buffers_per_shader_stage: 8,
        ..wgpu::Limits::downlevel_defaults()
    });
    match acquired {
        Ok(Some(context)) if context.evidence().is_hardware() => {
            eprintln!("[prism_world_gpu::scatter_cull] {:?}", context.evidence());
            Some(context)
        }
        Ok(Some(context)) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "PRISM_REQUIRE_GPU is set but the only adapter is software: {:?}",
                context.evidence()
            );
            eprintln!(
                "[prism_world_gpu::scatter_cull] software adapter, skipped: {:?}",
                context.evidence()
            );
            None
        }
        Ok(None) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "PRISM_REQUIRE_GPU is set but no adapter was found"
            );
            eprintln!("[prism_world_gpu::scatter_cull] no adapter, skipped");
            None
        }
        Err(error) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "PRISM_REQUIRE_GPU is set but headless acquisition failed: {error}"
            );
            eprintln!("[prism_world_gpu::scatter_cull] acquisition failed, skipped: {error}");
            None
        }
    }
}

/// A box frustum: `x, y` inside `[-100, 100]`, `z` inside `(-100, 200]`.
fn frustum() -> [FrustumPlane; 6] {
    [
        FrustumPlane::new([1.0, 0.0, 0.0], 100.0),
        FrustumPlane::new([-1.0, 0.0, 0.0], 100.0),
        FrustumPlane::new([0.0, 1.0, 0.0], 100.0),
        FrustumPlane::new([0.0, -1.0, 0.0], 100.0),
        FrustumPlane::new([0.0, 0.0, 1.0], 100.0),
        FrustumPlane::new([0.0, 0.0, -1.0], 200.0),
    ]
}

/// Three scatter layers, each with its own index span.
fn groups() -> Vec<ScatterCullGroup> {
    vec![
        ScatterCullGroup::new(36, 0, 0),
        ScatterCullGroup::new(6, 36, 0),
        ScatterCullGroup::new(12, 42, 7),
    ]
}

/// The words of one packed batch, flattened for the golden twin.
struct TwinWords {
    uniform: Vec<i32>,
    candidates: Vec<i32>,
    groups: Vec<u32>,
    occluders: Vec<u32>,
}

impl TwinWords {
    fn of(packed: &ScatterCullPacked) -> Self {
        Self {
            uniform: packed
                .uniform
                .rows
                .iter()
                .flat_map(|row| row.words())
                .collect(),
            candidates: packed
                .candidates
                .iter()
                .flat_map(|candidate| candidate.rows.iter().flat_map(|row| row.words()))
                .collect(),
            groups: packed
                .groups
                .iter()
                .flat_map(ScatterCullGroupEntry::words)
                .collect(),
            occluders: packed.occluders.clone(),
        }
    }

    fn input(&self) -> reference::TwinInput<'_> {
        reference::TwinInput {
            uniform: &self.uniform,
            candidates: &self.candidates,
            groups: &self.groups,
            occluders: &self.occluders,
        }
    }
}

/// Builds a stage sized exactly to `packed` and dispatches it on `context`.
fn dispatch(context: &GpuContext, packed: &ScatterCullPacked) -> ScatterCullReadback {
    let instances = packed.instance_count();
    let groups = packed.group_count();
    let cells = packed.occluder_cells().unwrap_or(0);
    let budget = ScatterCullBudget::for_instances_and_occluders(instances, groups, cells);
    let stage = GpuScatterCull::new(context, instances, groups, cells, &budget)
        .expect("the stage accepts the batch it was sized for");
    stage
        .dispatch_packed_raw(context, packed)
        .expect("the device dispatch succeeds")
}

/// Asserts the device bytes, the host plan and the golden twin all agree.
fn assert_three_way_parity(packed: &ScatterCullPacked, readback: &ScatterCullReadback) {
    let plan = scatter_cull_plan_from_packed(packed);
    let words = TwinWords::of(packed);
    let twin = reference::twin_state(&words.input());

    assert_eq!(
        readback.state_bytes(),
        twin.state_bytes(),
        "the GPU state must equal the golden twin byte for byte"
    );
    assert_eq!(
        readback.state_bytes(),
        plan.state_bytes(),
        "the GPU state must equal the host plan byte for byte"
    );
    assert_eq!(readback.visible(), Some(plan.visible));
    assert_eq!(readback.records(), plan.records);
    assert_eq!(readback.verdicts(), plan.verdicts);
    // The host plan trims the run plane to the survivors; the device returns the
    // whole plane, so the tail must be the zero padding the kernel writes.
    let plane = readback.instance_plane();
    let visible = plan.visible as usize;
    assert_eq!(
        &plane[..visible],
        plan.instances.as_slice(),
        "the run plane is group major with ascending slots inside a group"
    );
    assert!(
        plane[visible..].iter().all(|word| *word == 0),
        "the run plane tail must be zero padded so the buffer is a pure value"
    );
}

/// A scatter patch with survivors, margin cases, culled instances and every
/// group occupied: the fixture the whole file turns on.
///
/// Layout: 48 instances across three layers, 16 per layer, at `x = -94 .. 94`
/// in steps of 4. Even instances carry an occlusion rectangle inside a fully
/// near band, so roughly half the patch is culled by occlusion and the outer
/// two are culled by the frustum.
fn patch() -> (ScatterCullConfig, Vec<ScatterCullInstance>, Vec<u32>) {
    let mut config = ScatterCullConfig::for_camera([0.0; 3], frustum());
    config.occlusion = true;
    config.occluder_cells = [8, 8];

    // Every cell in row 0 is near, so a rectangle covering it is fully covered.
    let mut occluders = vec![SCATTER_CULL_DEPTH_FAR; 64];
    for cell in occluders.iter_mut().take(8) {
        *cell = 5;
    }

    let mut instances = Vec::new();
    for index in 0..48_u32 {
        let layer = index % 3;
        let x = -94.0 + f64::from(index) * 4.0;
        let mut item =
            ScatterCullInstance::new(layer, ScatterBounds::sphere([x as f32, 0.0, 10.0], 3.0))
                .with_lod((index % 3) as u8)
                .with_screen_error(0.5 * (index % 4) as f32);
        if index % 2 == 0 {
            item = item.with_occluder_rect(ScatterCullRect::new([0, 0], [7, 0], 50));
        }
        instances.push(item);
    }
    (config, instances, occluders)
}

#[test]
fn a_device_dispatch_reproduces_the_host_twin_byte_for_byte() {
    let Some(context) = context() else {
        return;
    };
    let (config, instances, occluders) = patch();
    let groups = groups();
    let packed = config
        .pack(&instances, &groups, &occluders)
        .expect("the patch packs");

    let readback = dispatch(&context, &packed);
    let plan = scatter_cull_plan_from_packed(&packed);
    // The fixture must actually exercise both verdicts and every group, or the
    // byte comparison would be checking a degenerate frame.
    assert!(plan.visible > 0, "the patch must keep some instances");
    assert!(
        plan.visible < plan.instance_count(),
        "the patch must cull some instances"
    );
    for (layer, record) in plan.records.iter().enumerate() {
        assert!(
            record.instance_count > 0,
            "layer {layer} has no survivor, so the fixture is not exercising it"
        );
    }
    assert_three_way_parity(&packed, &readback);
}

#[test]
fn two_device_dispatches_are_byte_identical() {
    let Some(context) = context() else {
        return;
    };
    let (config, instances, occluders) = patch();
    let packed = config
        .pack(&instances, &groups(), &occluders)
        .expect("the patch packs");

    let first = dispatch(&context, &packed);
    let second = dispatch(&context, &packed);
    assert_eq!(
        first.state_bytes(),
        second.state_bytes(),
        "the records must not depend on dispatch history"
    );
    // And a fresh stage on the same device agrees with the first stage, so the
    // result does not depend on buffer allocation order either.
    let mut reordered = instances.clone();
    reordered.reverse();
    let repacked = config
        .pack(&reordered, &groups(), &occluders)
        .expect("the reversed patch packs");
    let reversed = dispatch(&context, &repacked);
    assert_ne!(
        reversed.state_bytes(),
        first.state_bytes(),
        "reversing the input must change the slot order"
    );
    assert_eq!(
        reversed.visible(),
        first.visible(),
        "reversing the input must not change which instances survive"
    );
}

#[test]
fn the_device_keeps_the_documented_conservatism_margin() {
    let Some(context) = context() else {
        return;
    };
    // One meaningful plane at `x = 0`; every other plane is far out of the way,
    // so the x rule is the only one that can reject these instances.
    let mut config = ScatterCullConfig::for_camera(
        [0.0; 3],
        [
            FrustumPlane::new([1.0, 0.0, 0.0], 0.0),
            FrustumPlane::new([-1.0, 0.0, 0.0], 4_096.0),
            FrustumPlane::new([0.0, 1.0, 0.0], 4_096.0),
            FrustumPlane::new([0.0, -1.0, 0.0], 4_096.0),
            FrustumPlane::new([0.0, 0.0, 1.0], 4_096.0),
            FrustumPlane::new([0.0, 0.0, -1.0], 4_096.0),
        ],
    );
    config.max_plane_distance = 8_192.0;

    let points = [-100.0_f32, -102.1, -102.375, -102.4, -102.5, -103.0];
    let instances: Vec<_> = points
        .iter()
        .map(|x| ScatterCullInstance::new(0, ScatterBounds::sphere([*x, 0.0, 0.0], 102.0)))
        .collect();
    let groups = [ScatterCullGroup::new(36, 0, 0)];
    let packed = config
        .pack(&instances, &groups, &[])
        .expect("the margin sweep packs");

    let readback = dispatch(&context, &packed);
    // The kernel's radius carries the slack, so its rule is `x < -102.3751`:
    // the host's exact rule rejects -102.1 and the kernel keeps it, which is a
    // wasted draw and never a missing one. -102.4 is already past the margin,
    // so both sides drop it.
    assert_eq!(readback.verdicts(), [1, 1, 1, 0, 0, 0]);
    assert_eq!(scatter_cull_verdicts(&packed), readback.verdicts());
    assert_three_way_parity(&packed, &readback);
}

#[test]
fn a_fully_culled_batch_still_reports_one_record_per_group() {
    let Some(context) = context() else {
        return;
    };
    // Every instance is far outside the frustum, so no group has a survivor.
    let config = ScatterCullConfig::for_camera([0.0; 3], frustum());
    let instances: Vec<_> = (0..6_u32)
        .map(|index| {
            ScatterCullInstance::new(index % 3, ScatterBounds::sphere([0.0, 0.0, 900.0], 2.0))
        })
        .collect();
    let packed = config
        .pack(&instances, &groups(), &[])
        .expect("the culled batch packs");

    let readback = dispatch(&context, &packed);
    assert_eq!(readback.visible(), Some(0));
    let records = readback.records();
    assert_eq!(records.len(), 3, "one record per declared group");
    for record in &records {
        assert_eq!(record.instance_count, 0);
        assert_eq!(record.first_instance, 0);
    }
    // The spans survive so the renderer can still issue an empty draw.
    assert_eq!(records[0].index_count, 36);
    assert_eq!(records[1].first_index, 36);
    assert_eq!(records[2].base_vertex, 7);
    assert_three_way_parity(&packed, &readback);
}

#[test]
fn the_occluder_flag_and_the_pyramid_reach_the_device() {
    let Some(context) = context() else {
        return;
    };
    let mut config = ScatterCullConfig::for_camera([0.0; 3], frustum());
    config.occlusion = true;
    config.occluder_cells = [4, 4];
    let mut occluders = vec![SCATTER_CULL_DEPTH_FAR; 16];
    occluders[5] = 10;
    occluders[6] = 20;

    let instances = [
        // Covered by the near band with a near depth beyond it: culled.
        ScatterCullInstance::new(0, ScatterBounds::sphere([0.0, 0.0, 0.0], 1.0))
            .with_occluder_rect(ScatterCullRect::new([1, 1], [2, 1], 50)),
        // Same rectangle, but nearer than the occluders: kept.
        ScatterCullInstance::new(0, ScatterBounds::sphere([0.0, 0.0, 0.0], 1.0))
            .with_occluder_rect(ScatterCullRect::new([1, 1], [2, 1], 5)),
        // The rectangle reaches a far cell, so coverage is incomplete: kept.
        ScatterCullInstance::new(0, ScatterBounds::sphere([0.0, 0.0, 0.0], 1.0))
            .with_occluder_rect(ScatterCullRect::new([1, 1], [2, 2], 50)),
        // No rectangle: the flag is clear and the rule is skipped.
        ScatterCullInstance::new(0, ScatterBounds::sphere([0.0, 0.0, 0.0], 1.0)),
    ];
    let groups = [ScatterCullGroup::new(50, 0, 0)];
    let packed = config
        .pack(&instances, &groups, &occluders)
        .expect("the occlusion batch packs");
    assert_eq!(
        packed.candidate_word(0, 2),
        Some(SCATTER_CULL_FLAG_OCCLUDER_RECT)
    );
    assert_eq!(packed.candidate_word(3, 2), Some(0));

    let readback = dispatch(&context, &packed);
    assert_eq!(readback.verdicts(), [0, 1, 1, 1]);
    assert_three_way_parity(&packed, &readback);
}

#[test]
fn the_candidate_pass_covers_a_partial_final_workgroup() {
    let Some(context) = context() else {
        return;
    };
    // 130 instances: three whole 64-thread workgroups and a fourth with two
    // live threads. A kernel that dropped the tail would lose the last two.
    let config = ScatterCullConfig::for_camera([0.0; 3], frustum());
    let mut instances = Vec::new();
    for index in 0..130_u32 {
        let x = -99.0 + index as f32 * 1.5;
        instances.push(ScatterCullInstance::new(
            index % 3,
            ScatterBounds::sphere([x, 0.0, 0.0], 0.5),
        ));
    }
    let packed = config
        .pack(&instances, &groups(), &[])
        .expect("the padded batch packs");
    assert_eq!(packed.instance_count(), 130);

    let readback = dispatch(&context, &packed);
    // The last two instances are inside the frustum, so their verdicts must be
    // present and set.
    assert_eq!(readback.verdicts()[128], 1);
    assert_eq!(readback.verdicts()[129], 1);
    assert_three_way_parity(&packed, &readback);
}
