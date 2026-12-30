// The GI spatial filter: the à-trous gate as a pure function (D1) and the real
// pass over a physical GPU's cell table (D2).
//
// The pass exists because neither of its neighbours in the pipeline can do this
// job: the temporal blend is a per-cell exponential moving average with no
// neighbour read, and the composite's bilateral upsample has exactly one radiance
// per cell, so a noisy cell becomes a noisy `cell_size` square. See §24.6 and
// §25.1 of `docs/prism_native_lighting_m1_implementation_status_zh.md`.

use super::{
    GI_DENOISE_LEVELS, GI_DENOISE_NORMAL_COS, GI_DENOISE_PARAM_BYTES, GI_DENOISE_PLANE_METRES,
    GI_DENOISE_PLANE_SIGMA_SCALE, GI_DENOISE_WORKGROUP_X, GiCellGrid, GiDenoiseTap, LightingGpuState,
    gi_denoise_neighbour, gi_denoise_plane_sigma, gi_denoise_resolve, gi_denoise_stride,
    gi_denoise_taps, gi_denoise_weight, gi_denoise_weights,
};
use crate::lighting_gpu::{GiViewKey, MAX_GI_SURFACES, OUTPUT_BYTES};
use prism_ecs::prelude::Entity;
use prism_render_driver as rhi;
use prism_render_driver::{Extent3d, RenderQueue};
use prism_render_runtime::RenderRuntime;
use prism_render_driver_wgpu::{require_hardware_gpu, WgpuInstance};

fn camera(index: u64) -> Entity {
    Entity::from_bits((1u64 << 32) | index).unwrap()
}

fn grid(cells_x: u32, cells_y: u32) -> GiCellGrid {
    GiCellGrid {
        cells_x,
        cells_y,
        cell_size: 12,
        cell_count: cells_x * cells_y,
    }
}

/// A tap on the receiver's own plane at `offset` cells away, in metres.
fn coplanar_tap(offset: [f32; 2], plane: f32) -> GiDenoiseTap {
    GiDenoiseTap {
        position: [offset[0] * 0.05, offset[1] * 0.05, plane],
        normal: [0.0, 0.0, 1.0],
        covered: true,
    }
}

fn rotated_normal(degrees: f32) -> [f32; 3] {
    let radians = degrees * core::f32::consts::PI / 180.0;
    [0.0, -radians.sin(), radians.cos()]
}

/// The tent weight of the 3x3 kernel, in the order
/// [`gi_denoise_weights`] returns.
fn tent(i: i32, j: i32) -> f32 {
    (2.0 - (i as f32).abs()) * (2.0 - (j as f32).abs()) / 16.0
}

// D1: on one plane with one normal every gate is open, so the weights are exactly
// the tent kernel, and a tent kernel sums to one. If this fails the filter either
// gains or loses energy on the easiest scene there is.
#[test]
fn same_plane_and_normal_weights_sum_to_one() {
    let grid = grid(8, 8);
    let cell = 3 * 8 + 3;
    let receiver = coplanar_tap([0.0, 0.0], 4.0);
    let taps: [GiDenoiseTap; 9] = core::array::from_fn(|slot| {
        let j = slot as i32 / 3 - 1;
        let i = slot as i32 % 3 - 1;
        coplanar_tap([i as f32, j as f32], 4.0)
    });
    let weights = gi_denoise_weights(grid, cell, 1, receiver, taps);
    let sum: f32 = weights.iter().sum();
    assert!(
        (sum - 1.0).abs() <= 1.0e-6,
        "coplanar weights must be normalised, sum was {sum} ({weights:?})"
    );
    for (slot, weight) in weights.iter().enumerate() {
        let expected = tent(slot as i32 % 3 - 1, slot as i32 / 3 - 1);
        assert!(
            (weight - expected).abs() <= 1.0e-6,
            "slot {slot} must carry the tent weight {expected}, was {weight} ({weights:?})"
        );
    }
}

// D1: a neighbour across a step is refused *exactly*, not merely down-weighted.
// The step is measured against the receiver's tangent plane, so it holds on any
// orientation — §25.3 records what an axis-aligned depth gate cost on a 45°
// surface.
#[test]
fn a_step_across_the_plane_closes_the_gate() {
    // The plane sits at the origin so that the gate's limit is representable as
    // an f32 offset; at `z = 4` the nearest f32 above 4.0 is already 0.05 + 2e-7,
    // which would test the bit pattern of the fixture, not the rule.
    let receiver = coplanar_tap([0.0, 0.0], 0.0);
    let mut tap = coplanar_tap([1.0, 0.0], 0.0);
    // Just inside the gate: still a neighbour.
    tap.position[2] = GI_DENOISE_PLANE_METRES * 0.5;
    assert!(
        gi_denoise_weight(receiver.position, receiver.normal, tap, tent(1, 0)) > 0.0,
        "a neighbour inside the plane gate must contribute"
    );
    // Exactly on the limit: still admitted (the test is `<=`).
    tap.position[2] = GI_DENOISE_PLANE_METRES;
    assert!(
        gi_denoise_weight(receiver.position, receiver.normal, tap, tent(1, 0)) > 0.0,
        "the plane gate is inclusive at the limit"
    );
    // A real step: refused, bit-exactly zero.
    tap.position[2] = GI_DENOISE_PLANE_METRES * 1.5;
    assert_eq!(
        gi_denoise_weight(receiver.position, receiver.normal, tap, tent(1, 0)),
        0.0,
        "a neighbour on the far side of a step must not leak radiance"
    );
}

// D1: a crease is refused as well. 40° is the case the task names; 20° must
// survive but contribute less than the coplanar neighbour, because the gate is a
// gate and the exponent is a shape, not a second gate.
#[test]
fn a_crease_beyond_the_normal_gate_is_refused() {
    let receiver = coplanar_tap([0.0, 0.0], 4.0);
    let mut tap = coplanar_tap([1.0, 0.0], 4.0);
    tap.normal = rotated_normal(40.0);
    assert!(
        (40.0f32.to_radians().cos() as f32) < GI_DENOISE_NORMAL_COS,
        "the fixture must be outside the documented gate"
    );
    assert_eq!(
        gi_denoise_weight(receiver.position, receiver.normal, tap, tent(1, 0)),
        0.0,
        "a 40° normal difference must close the gate exactly"
    );
    tap.normal = rotated_normal(20.0);
    let bent = gi_denoise_weight(receiver.position, receiver.normal, tap, tent(1, 0));
    assert!(bent > 0.0, "a 20° bend is the same surface, bent");
    let flat = gi_denoise_weight(receiver.position, receiver.normal, receiver, tent(1, 0));
    assert!(
        bent < flat,
        "a bent neighbour must weigh less than a coplanar one: {bent} vs {flat}"
    );
}

// D1: an uncovered tap is not a neighbour, whatever its recorded plane says. This
// is the "背景 cell 不参与" rule: a background cell's published position is zero,
// which would otherwise sit 4 m off the plane and pass a naive test.
#[test]
fn an_uncovered_tap_never_contributes() {
    let receiver = coplanar_tap([0.0, 0.0], 4.0);
    let mut tap = coplanar_tap([1.0, 0.0], 4.0);
    tap.covered = false;
    tap.position = [0.0, 0.0, 0.0];
    assert_eq!(
        gi_denoise_weight(receiver.position, receiver.normal, tap, tent(1, 0)),
        0.0,
        "an uncovered cell carries no transport for its neighbour"
    );
}

// D1: when every tap closes, the receiver keeps its own radiance rather than
// fading toward zero, which is the one behaviour that keeps the filter from
// inventing a dark ring around every isolated cell.
#[test]
fn a_fully_gated_receiver_keeps_its_own_radiance() {
    let grid = grid(4, 4);
    let receiver = GiDenoiseTap {
        position: [1.0, 2.0, 3.0],
        normal: [0.0, 0.0, 1.0],
        covered: true,
    };
    let taps: [GiDenoiseTap; 9] = core::array::from_fn(|slot| GiDenoiseTap {
        position: [f32::NAN, 0.0, 0.0],
        normal: [0.0, 0.0, 1.0],
        covered: slot == 4,
    });
    let weights = gi_denoise_weights(grid, 5, 1, receiver, taps);
    assert_eq!(weights, [0.0; 9], "a NaN position closes its tap");
    let fallback = [0.25, 0.5, 0.75];
    let radiances = [[0.0f32; 3]; 9];
    assert_eq!(
        gi_denoise_resolve(weights, radiances, fallback),
        fallback,
        "a receiver with no surviving neighbour keeps its traced value"
    );
}

// D1: the level stride is what makes this à-trous rather than a 3x3 blur, and the
// clamped neighbour index is what keeps the border from wrapping into the row
// above (the same rule the composite's bilinear tap follows).
#[test]
fn level_strides_grow_and_border_indices_clamp() {
    assert_eq!(gi_denoise_stride(0), 1);
    assert_eq!(gi_denoise_stride(1), 2);
    assert_eq!(gi_denoise_stride(2), 4);
    assert_eq!(gi_denoise_stride(usize::BITS as usize), 0);
    assert_eq!(gi_denoise_stride(0) << (GI_DENOISE_LEVELS - 1), 4);
    let grid = grid(8, 8);
    // Top-left corner: both negative offsets clamp to cell 0, never to the last
    // cell of the previous row.
    assert_eq!(gi_denoise_neighbour(0, grid, 1, [-1, -1]), 0);
    // Bottom-right corner: both positive offsets clamp to the last cell.
    assert_eq!(gi_denoise_neighbour(63, grid, 4, [1, 1]), 63);
    // Interior, level 2 (stride 4) from the centre of a row.
    let taps = gi_denoise_taps(2 * 8 + 4, grid, 4);
    assert_eq!(taps[4], 2 * 8 + 4, "the centre tap is the receiver itself");
    assert_eq!(taps[0], 0 * 8 + 0, "row-major order: the first tap is (-1,-1)");
    // Stride applies to both axes: row 2 + 4 lands on row 6, and the column
    // clamps from 8 to the last one.
    assert_eq!(taps[8], 6 * 8 + 7, "(+1,+1) is four cells away on both axes");
}

// D1: the plane falloff is scaled by the receiver's distance from the eye, so the
// same offset is "near" close up and "far" on a distant wall. The unit floor is
// what keeps that from collapsing inside the unit sphere.
#[test]
fn the_plane_sigma_follows_the_receiver_distance() {
    assert_eq!(
        gi_denoise_plane_sigma([0.0, 0.0, 0.0]),
        GI_DENOISE_PLANE_SIGMA_SCALE,
        "inside the unit sphere the scale is the floor, not |p|"
    );
    assert_eq!(
        gi_denoise_plane_sigma([0.0, 0.0, 10.0]),
        GI_DENOISE_PLANE_SIGMA_SCALE * 10.0
    );
}

// ---------------------------------------------------------------------------
// D2: the real pass on a physical GPU.
// ---------------------------------------------------------------------------

/// One published surface record: `position, normal, albedo, ambient,
/// candidate_range`, eighty bytes, exactly what the cell build pass writes.
fn surface_record(position: [f32; 3], normal: [f32; 3], identity: u32) -> [u8; 80] {
    let mut words = [0.0f32; 20];
    words[0..3].copy_from_slice(&position);
    words[3] = 1.0; // `position.w`: the coverage marker the filter reads.
    words[4..7].copy_from_slice(&normal);
    words[8..11].copy_from_slice(&[0.5, 0.5, 0.5]);
    // `candidate_range.zw` holds the stable identity the temporal blend compares.
    let identity = identity.to_le_bytes();
    let mut record = [0u8; 80];
    record[..64].copy_from_slice(bytemuck::cast_slice(&words[..16]));
    record[64..68].copy_from_slice(&0u32.to_le_bytes());
    record[68..72].copy_from_slice(&0u32.to_le_bytes());
    record[72..76].copy_from_slice(&identity);
    record[76..80].copy_from_slice(&identity);
    record
}

fn radiance_table(values: impl Fn(u32, u32) -> [f32; 3], grid: GiCellGrid) -> Vec<u8> {
    let mut words = vec![[0.0f32; 4]; grid.cell_count as usize];
    for y in 0..grid.cells_y {
        for x in 0..grid.cells_x {
            let cell = (y * grid.cells_x + x) as usize;
            let value = values(x, y);
            words[cell] = [value[0], value[1], value[2], 1.0];
        }
    }
    bytemuck::cast_slice(&words).to_vec()
}

/// Dispatches the three à-trous levels as three passes in one encoder: each level
/// reads what the previous one wrote, so the barrier between passes is the
/// ordering, not the encoder boundary.
fn dispatch_denoise<I>(
    lighting: &LightingGpuState<I>,
    view: GiViewKey,
    grid: GiCellGrid,
    runtime: &RenderRuntime<I>,
) -> Option<prism_render_driver::BufferId>
where
    I: rhi::Instance + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: rhi::FrameSync,
{
    let passes = lighting.denoise_passes_for_view(view, grid, runtime)?;
    let mut encoder = rhi::CommandEncoder::new();
    for (level, pass) in passes.iter().enumerate() {
        encoder.push_compute_pass(
            Some(std::format!("prism-test-gi-denoise-{level}")),
            vec![
                rhi::ComputeCommand::SetPipeline(pass.pipeline),
                rhi::ComputeCommand::SetBindGroup {
                    index: 0,
                    bind_group: pass.bind_group,
                    dynamic_offsets: Vec::new(),
                },
                rhi::ComputeCommand::Dispatch {
                    x: pass.workgroups,
                    y: 1,
                    z: 1,
                },
            ],
        );
    }
    runtime.queue().submit(&[encoder.finish()]);
    assert!(runtime.wait_idle(), "the filter completes on the GPU");
    lighting.denoise_output(view)
}

fn radiance_at(bytes: &[u8], cell: u32) -> [f32; 3] {
    let offset = cell as usize * 16;
    let words: [f32; 4] = bytemuck::pod_read_unaligned(&bytes[offset..offset + 16]);
    [words[0], words[1], words[2]]
}

/// Mean and variance of one channel over a cell rectangle, read from the table.
fn moments(bytes: &[u8], grid: GiCellGrid, channel: usize, x0: u32, x1: u32) -> (f64, f64) {
    let mut count = 0u32;
    let mut sum = 0.0f64;
    let mut sum_squares = 0.0f64;
    for y in 0..grid.cells_y {
        for x in x0..x1 {
            let cell = y * grid.cells_x + x;
            let value = f64::from(radiance_at(bytes, cell)[channel]);
            sum += value;
            sum_squares += value * value;
            count += 1;
        }
    }
    let mean = sum / f64::from(count);
    (mean, sum_squares / f64::from(count) - mean * mean)
}

fn digest(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn headless() -> Option<RenderRuntime<WgpuInstance>> {
    let extent = Extent3d::new_2d(64, 64);
    let runtime = match RenderRuntime::headless(WgpuInstance::new(), extent) {
        Ok(runtime) => runtime,
        Err(prism_render_runtime::RenderInitError::NoAdapter) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1 but no adapter was found"
            );
            eprintln!("SKIPPED GI denoise acceptance: no adapter");
            return None;
        }
        Err(error) => panic!("GI denoise device creation failed: {error}"),
    };
    if !matches!(
        runtime.adapter_info().device_type,
        rhi::DeviceType::IntegratedGpu | rhi::DeviceType::DiscreteGpu
    ) {
        assert!(
            !require_hardware_gpu(),
            "GI denoise acceptance requires a physical GPU"
        );
        eprintln!("SKIPPED GI denoise acceptance: non-hardware adapter");
        return None;
    }
    Some(runtime)
}

fn publish(lighting: &LightingGpuState<WgpuInstance>, records: &[u8], runtime: &RenderRuntime<WgpuInstance>) {
    let surfaces = lighting.bundle.current().surfaces;
    runtime.queue().write_buffer(surfaces, 0, records);
}

// D2: the pass removes cell-scale noise without moving the mean, and it does not
// smear a radiance step across a plane break
#[test]
fn physical_gpu_gi_denoise_reduces_variance_keeps_mean_and_the_edge() {
    let Some(runtime) = headless() else {
        return;
    };
    let mut runtime = runtime;
    let lighting = LightingGpuState::new(&mut runtime).unwrap();
    let grid = grid(16, 16);
    let view = GiViewKey::new(camera(1), 3);
    lighting.prepare_view_lanes(&[view], &runtime);
    let output = lighting
        .gi_view_output(view)
        .expect("the view owns a radiance lane");

    // --- Scene 1: one flat plane, one random +-0.5 draw per cell. ------------
    //
    // A coplanar plane with one normal opens every gate, so what is left is the
    // kernel itself. The draws are pseudo-random rather than alternating: a
    // checkerboard is the kernel's own null space (every tap pair cancels), and
    // a variance measured on it would flatter the filter instead of describing
    // the per-cell noise a single traced ray per cell actually produces.
    let plane = 4.0f32;
    let mut records = Vec::new();
    for y in 0..grid.cells_y {
        for x in 0..grid.cells_x {
            let cell = y * grid.cells_x + x;
            let position = [f32::from(x as u16) * 0.05, f32::from(y as u16) * 0.05, plane];
            records.extend_from_slice(&surface_record(position, [0.0, 0.0, 1.0], cell + 1));
        }
    }
    publish(&lighting, &records, &runtime);
    let draw = |cell: u32| {
        // xorshift32: deterministic, so a failure reproduces, and white enough
        // that no tap pair cancels.
        let mut state = cell.wrapping_mul(2_654_435_761) | 1;
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        if state & 1 == 0 { 1.0 } else { -1.0 }
    };
    let noised = radiance_table(
        |x, y| {
            let value = 1.0 + 0.5 * draw(y * grid.cells_x + x);
            [value, value, value]
        },
        grid,
    );
    runtime.queue().write_buffer(output, 0, &noised);
    let before = runtime
        .queue()
        .read_buffer(output, u64::from(grid.cell_count) * 16)
        .expect("the radiance table is readable");

    let filtered = dispatch_denoise(&lighting, view, grid, &runtime).expect("the filter dispatches");
    let after = runtime
        .queue()
        .read_buffer(filtered, u64::from(grid.cell_count) * 16)
        .expect("the filtered table is readable");

    // Interior only: the border replicates its own neighbour, which is the kernel's
    // documented clamping, not a statistic worth averaging.
    let (mean_before, variance_before) = moments(&before, grid, 0, 1, grid.cells_x - 1);
    let (mean_after, variance_after) = moments(&after, grid, 0, 1, grid.cells_x - 1);
    assert!(
        variance_before > 0.2,
        "the fixture must actually carry noise, variance was {variance_before}"
    );
    assert!(
        variance_after * 3.0 <= variance_before,
        "the filter must cut the variance at least threefold: {variance_before} -> {variance_after}"
    );
    let drift = (mean_after - mean_before).abs() / mean_before;
    assert!(
        drift <= 0.02,
        "the mean must stay within 2%: {mean_before} -> {mean_after} ({:.3}%)",
        drift * 100.0
    );
    eprintln!(
        "GI denoise variance {} -> {} ({:.2}x), mean drift {:.4}%",
        variance_before,
        variance_after,
        variance_before / variance_after.max(f64::MIN_POSITIVE),
        drift * 100.0
    );

    // --- Scene 2: two parallel planes one metre apart, 1.0 against 0.1. -------
    //
    // One metre of out-of-plane offset is twenty times the gate, so the step must
    // survive the filter: the two sides keep their own radiance and the contrast
    // between them does not collapse toward the mean.
    let mut records = Vec::new();
    for y in 0..grid.cells_y {
        for x in 0..grid.cells_x {
            let cell = y * grid.cells_x + x;
            let depth = if x < grid.cells_x / 2 { plane } else { plane + 1.0 };
            let position = [f32::from(x as u16) * 0.05, f32::from(y as u16) * 0.05, depth];
            records.extend_from_slice(&surface_record(position, [0.0, 0.0, 1.0], cell + 1));
        }
    }
    publish(&lighting, &records, &runtime);
    let stepped = radiance_table(
        |x, _| {
            if x < grid.cells_x / 2 {
                [1.0, 0.5, 0.25]
            } else {
                [0.1, 0.05, 0.025]
            }
        },
        grid,
    );
    runtime.queue().write_buffer(output, 0, &stepped);
    let before = runtime
        .queue()
        .read_buffer(output, u64::from(grid.cell_count) * 16)
        .expect("the radiance table is readable");
    let filtered = dispatch_denoise(&lighting, view, grid, &runtime).expect("the filter dispatches");
    let after = runtime
        .queue()
        .read_buffer(filtered, u64::from(grid.cell_count) * 16)
        .expect("the filtered table is readable");

    let left = grid.cells_y / 2 * grid.cells_x + (grid.cells_x / 2 - 1);
    let right = grid.cells_y / 2 * grid.cells_x + grid.cells_x / 2;
    let contrast_before = radiance_at(&before, left)[0] - radiance_at(&before, right)[0];
    let contrast_after = radiance_at(&after, left)[0] - radiance_at(&after, right)[0];
    assert!(
        contrast_after > 0.9 * contrast_before,
        "a 1 m plane break must survive the filter: {contrast_before} -> {contrast_after}"
    );
    let far_left = grid.cells_y / 2 * grid.cells_x + 1;
    assert!(
        (radiance_at(&after, far_left)[0] - 1.0).abs() <= 1.0e-6,
        "a flat region keeps its traced value exactly"
    );
    eprintln!(
        "GI denoise edge contrast {contrast_before} -> {contrast_after} ({:.4}x)",
        contrast_after / contrast_before
    );
}

// D2: with the pass off, the frame is bit-for-bit the frame it was before the pass
// existed. The only thing that changes when a world opts in is that the lane gains
// a scratch table, three parameter records and three groups — allocations and one
// upload, no dispatch and no composite binding — so the bytes the old path writes
// must be identical. Both totals are printed as digests for the record.
#[test]
fn physical_gpu_gi_denoise_off_path_is_bit_identical() {
    let Some(runtime) = headless() else {
        return;
    };
    let mut runtime = runtime;
    let lighting = LightingGpuState::new(&mut runtime).unwrap();
    let grid = grid(8, 8);
    let view = GiViewKey::new(camera(1), 11);
    lighting.prepare_view_lanes(&[view], &runtime);
    let output = lighting
        .gi_view_output(view)
        .expect("the view owns a radiance lane");

    let mut records = Vec::new();
    for y in 0..grid.cells_y {
        for x in 0..grid.cells_x {
            let cell = y * grid.cells_x + x;
            let position = [f32::from(x as u16) * 0.05, f32::from(y as u16) * 0.05, 2.0];
            records.extend_from_slice(&surface_record(position, [0.0, 0.0, 1.0], cell + 1));
        }
    }
    publish(&lighting, &records, &runtime);
    let traced = radiance_table(|x, y| [0.4 + 0.01 * x as f32, 0.2 * y as f32, 0.9], grid);

    // The one frame both runs record: the temporal blend over the same history
    // state, which is what the composite reads when the filter is off.
    let run_frame = || {
        let pass = lighting
            .temporal_pass_for_view(view, grid.cell_count)
            .expect("the view owns a temporal lane");
        runtime.queue().write_buffer(output, 0, &traced);
        let counts: [u32; 4] = [grid.cell_count, 8, 1, 0];
        runtime.queue().write_buffer(
            pass.params,
            0,
            bytemuck::cast_slice(&counts),
        );
        let mut encoder = rhi::CommandEncoder::new();
        encoder.push_compute_pass(
            Some("prism-test-gi-denoise-off".into()),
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
        let radiance = runtime
            .queue()
            .read_buffer(output, u64::from(grid.cell_count) * 16)
            .expect("the radiance table is readable");
        let history = runtime
            .queue()
            .read_buffer(pass.history, super::GI_HISTORY_BYTES)
            .expect("the history table is readable");
        (radiance, history)
    };

    let (radiance_off, history_off) = run_frame();
    // Bring the filter's resources into existence, exactly as an opted-in world
    // would, but do not dispatch it.
    let passes = lighting
        .denoise_passes_for_view(view, grid, &runtime)
        .expect("an opted-in frame prepares three levels");
    assert_eq!(passes.len(), GI_DENOISE_LEVELS, "one pass per level");
    assert_eq!(
        passes[0].workgroups,
        grid.cell_count.div_ceil(GI_DENOISE_WORKGROUP_X),
        "one invocation per cell, in {} sized groups",
        GI_DENOISE_WORKGROUP_X
    );
    let (radiance_on, history_on) = run_frame();

    assert_eq!(
        radiance_off, radiance_on,
        "the pass's existence must not change one bit of the radiance table"
    );
    assert_eq!(
        history_off, history_on,
        "the pass's existence must not change one bit of the history table"
    );
    let scratch = lighting
        .denoise_output(view)
        .expect("the scratch table exists once the filter is prepared");
    let scratch_bytes = runtime
        .queue()
        .read_buffer(scratch, u64::from(grid.cell_count) * 16)
        .expect("the scratch table is readable");
    assert!(
        scratch_bytes.iter().all(|byte| *byte == 0),
        "a frame that does not dispatch the filter must not write its scratch table"
    );
    let mut combined = radiance_off.clone();
    combined.extend_from_slice(&history_off);
    combined.extend_from_slice(&radiance_on);
    combined.extend_from_slice(&history_on);
    eprintln!(
        "GI denoise off-path digest: radiance {:016x}, history {:016x}, unchanged {:016x} ({} bytes)",
        digest(&radiance_off),
        digest(&history_off),
        digest(&combined),
        combined.len()
    );
    assert_eq!(GI_DENOISE_PARAM_BYTES, 32, "two vec4 records");
    assert_eq!(OUTPUT_BYTES, u64::from(MAX_GI_SURFACES as u32) * 16);
}

// The frame grid is what binds the chain to a view: `frame.rs` records the three
// levels it gets here and then composites `denoise_output`, so the two accessors
// have to agree on the lane, the level count and where the result lands. That
// contract is what this case pins, on hardware, without building a frame graph.
#[test]
fn the_chain_resolves_per_view_and_its_result_lands_in_the_scratch() {
    let Some(runtime) = headless() else {
        return;
    };
    let mut runtime = runtime;
    let lighting = LightingGpuState::new(&mut runtime).unwrap();
    let grid = grid(16, 16);
    let view = GiViewKey::new(camera(1), 5);
    lighting.prepare_view_lanes(&[view], &runtime);
    let output = lighting
        .gi_view_output(view)
        .expect("the view owns a radiance lane");

    // A flat receiver plane so every gate opens: this case is about the chain's
    // plumbing, not about the kernel (the D2 case above measures that).
    let mut records = Vec::new();
    for y in 0..grid.cells_y {
        for x in 0..grid.cells_x {
            let cell = y * grid.cells_x + x;
            let position = [f32::from(x as u16) * 0.05, f32::from(y as u16) * 0.05, 4.0];
            records.extend_from_slice(&surface_record(position, [0.0, 0.0, 1.0], cell + 1));
        }
    }
    publish(&lighting, &records, &runtime);

    let passes = lighting
        .denoise_passes_for_view(view, grid, &runtime)
        .expect("a view with a lane resolves the chain");
    assert_eq!(
        passes.len(),
        GI_DENOISE_LEVELS,
        "three à-trous levels, all or nothing"
    );
    assert!(
        passes.iter().all(|pass| pass.pipeline == passes[0].pipeline),
        "one pipeline serves every level; only the binding changes"
    );
    let workgroups = grid.cell_count.div_ceil(GI_DENOISE_WORKGROUP_X);
    assert!(
        passes.iter().all(|pass| pass.workgroups == workgroups),
        "one invocation per cell at every level"
    );
    // Level 0 reads the traced table and level 1 reads the scratch, so the two
    // must not share a binding; checking the endpoints is enough to catch a chain
    // that collapsed to one group.
    assert_ne!(
        passes[0].bind_group, passes[1].bind_group,
        "even levels read the traced table and odd levels read the scratch"
    );

    // Re-resolving in the same frame must reuse the lane rather than allocate a
    // second scratch: `frame.rs` resolves once per output graph, and a second
    // table would be a leak the retire path never sees.
    let again = lighting
        .denoise_passes_for_view(view, grid, &runtime)
        .expect("the second resolution reuses the lane");
    assert!(again
        .iter()
        .zip(passes.iter())
        .all(|(left, right)| left.bind_group == right.bind_group));

    // A view without a lane cannot resolve a chain, and a grid with no cells
    // cannot either: both are the cases `frame.rs` must skip, not half-record.
    assert!(
        lighting
            .denoise_passes_for_view(GiViewKey::new(camera(9), 0), grid, &runtime)
            .is_none(),
        "a view with no lane resolves nothing"
    );
    assert!(
        lighting
            .denoise_passes_for_view(view, GiCellGrid::for_extent(0, 0), &runtime)
            .is_none(),
        "an empty grid resolves nothing"
    );

    // Noise that no tap pair cancels, so the filter has something to remove.
    let noised = radiance_table(
        |x, y| {
            let mut state = (y * grid.cells_x + x).wrapping_mul(2_654_435_761) | 1;
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let value = if state & 1 == 0 { 1.5 } else { 0.5 };
            [value, value, value]
        },
        grid,
    );
    runtime.queue().write_buffer(output, 0, &noised);
    let before = runtime
        .queue()
        .read_buffer(output, u64::from(grid.cell_count) * 16)
        .expect("the traced table is readable");

    let scratch = dispatch_denoise(&lighting, view, grid, &runtime)
        .expect("the chain dispatches and reports its scratch");
    assert_eq!(
        Some(scratch),
        lighting.denoise_output(view),
        "the accessor the composite uses must be the table the chain wrote"
    );
    let after = runtime
        .queue()
        .read_buffer(scratch, u64::from(grid.cell_count) * 16)
        .expect("the scratch table is readable");

    let (before_mean, before_variance) = moments(&before, grid, 0, 0, grid.cells_x);
    let (after_mean, after_variance) = moments(&after, grid, 0, 0, grid.cells_x);
    eprintln!(
        "GI denoise chain: variance {before_variance:.6} -> {after_variance:.6}, mean {before_mean:.6} -> {after_mean:.6}"
    );
    assert!(
        after_variance * 3.0 < before_variance,
        "the chain that `frame.rs` records has to remove noise: {before_variance} -> {after_variance}"
    );
    assert!(
        (after_mean - before_mean).abs() <= 0.02 * before_mean,
        "filtering must not move the mean: {before_mean} -> {after_mean}"
    );
}
