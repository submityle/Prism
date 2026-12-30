// GI cell build: one compute pass turns the GBuffer into one surface sample per
// screen cell, and a non-blocking readback publishes them.
//
// The pass has three halves that must agree word for word: the Rust record
// layout (`GI_CELL_RECORD_*`), the WGSL writer in `GI_CELL_BUILD_WGSL`, and the
// parser `GiCellSample::from_record`. This file pins all three, plus the
// admission rule that keeps the pass off by default.
//
// Evidence level D1 (CPU arithmetic, record layout, source text) and D2 (real
// GPU: a known 16x16 plane is built and read back). The D2 tests skip without a
// physical adapter unless `PRISM_REQUIRE_GPU` is set.

use super::{
    gi_cell_admission, gi_cell_bytes, gi_cell_center_texel, parse_gi_cell_records, GiCellGrid,
    GiCellSample, LightingGpuState, COMPOSITE_ALBEDO_FORMAT, COMPOSITE_NORMAL_FORMAT,
    COMPOSITE_POSITION_X_FORMAT, COMPOSITE_POSITION_Y_FORMAT, COMPOSITE_POSITION_Z_FORMAT,
    COMPOSITE_SURFACE_ID_FORMAT, GI_CELL_ALBEDO_OFFSET, GI_CELL_BUILD_WGSL, GI_CELL_RECORD_BYTES,
    GI_CELL_RECORD_WORDS, GI_CELL_VALID_OFFSET, GI_CELL_WORKGROUP_X, MAX_GI_CELLS, PARAM_BYTES,
};
use crate::lighting::LightingSurfaceInput;
use crate::tests::{require_gpu, write_lighting_test_gbuffer_pixel};
use bytemuck::bytes_of;
// `write_buffer`/`submit` are `RenderQueue` methods; the trait must be in scope
// even though the queue itself is handed to us by the runtime.
use prism_render_driver::RenderQueue;

/// A record of zeroes is exactly what the pass writes for a background cell.
fn background_record() -> Vec<u8> {
    vec![0u8; GI_CELL_RECORD_BYTES as usize]
}

/// Writes one cell record the way the shader does: three `vec4<f32>` words with
/// the validity flag in the position word's `w` lane.
fn record(position: [f32; 3], valid: bool, normal: [f32; 3], albedo: [f32; 3]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(GI_CELL_RECORD_BYTES as usize);
    for value in [
        position[0],
        position[1],
        position[2],
        if valid { 1.0 } else { 0.0 },
        normal[0],
        normal[1],
        normal[2],
        0.0,
        albedo[0],
        albedo[1],
        albedo[2],
        0.0,
    ] {
        bytes.extend_from_slice(&value.to_ne_bytes());
    }
    bytes
}

#[test]
fn the_cell_record_is_three_words_with_the_flag_in_the_position_word() {
    assert_eq!(GI_CELL_RECORD_WORDS, 3);
    assert_eq!(GI_CELL_RECORD_BYTES, 48);
    assert_eq!(GI_CELL_VALID_OFFSET, 12, "the flag is the position .w lane");
    assert_eq!(GI_CELL_ALBEDO_OFFSET, 32, "albedo is the third word");
    // Every record is 16-byte aligned by construction, which is what lets the
    // storage array be `array<vec4<f32>>` with stride 16 and no packing.
    assert_eq!(GI_CELL_RECORD_BYTES % 16, 0);
    let grid = GiCellGrid {
        cells_x: 4,
        cells_y: 3,
        cell_size: 8,
        cell_count: 12,
    };
    assert_eq!(gi_cell_bytes(grid), 12 * 48);
    assert_eq!(gi_cell_bytes(GiCellGrid::NONE), 0);
}

/// The shader and the host must count records the same way, or the parser reads
/// the wrong cell's bytes.
#[test]
fn the_shader_writes_three_words_per_cell_and_admits_on_the_gi_word() {
    assert!(GI_CELL_BUILD_WGSL.contains(&format!(
        "@compute @workgroup_size({GI_CELL_WORKGROUP_X}, 1, 1)"
    )));
    assert!(
        GI_CELL_BUILD_WGSL.contains("let base = cell * 3u;"),
        "one record is three vec4 words"
    );
    assert!(
        GI_CELL_BUILD_WGSL.contains("if (cell >= params.gi.z) {"),
        "the admission word is the only switch"
    );
    assert!(
        GI_CELL_BUILD_WGSL.contains("cell_records[base] = vec4<f32>(position, 1.0);"),
        "the covered cell carries its flag in the position word"
    );
    assert!(
        GI_CELL_BUILD_WGSL.contains("if (normal_sample.a <= 0.0 || surface_id == 0xffffffffu) {"),
        "the background test must be the composite's own predicate"
    );
    // The shader is assembled from the shared params/lights block, so the pass
    // reads the published `params.gi` and not a second copy of the grid ABI.
    let source = super::gi_cell_shader_source();
    assert!(source.contains("var<uniform> params: Params;"));
    assert!(source.contains("@group(0) @binding(8) var<storage, read_write> cell_records"));
}

#[test]
fn a_cell_samples_its_centre_not_its_corner() {
    let grid = GiCellGrid {
        cells_x: 4,
        cells_y: 3,
        cell_size: 8,
        cell_count: 12,
    };
    // 32x24 divides exactly, so no clamp is involved.
    assert_eq!(gi_cell_center_texel(0, grid, 32, 24), Some((4, 4)));
    assert_eq!(gi_cell_center_texel(1, grid, 32, 24), Some((12, 4)));
    assert_eq!(gi_cell_center_texel(3, grid, 32, 24), Some((28, 4)));
    assert_eq!(gi_cell_center_texel(4, grid, 32, 24), Some((4, 12)));
    assert_eq!(
        gi_cell_center_texel(11, grid, 32, 24),
        Some((28, 20)),
        "the last cell's centre is its own origin plus half an edge"
    );
}

/// The remainder column is narrower than a cell, so the mathematical centre
/// addresses a texel outside the plane. Clamping must keep the sample inside the
/// cell instead of wrapping or reading past the target.
#[test]
fn the_remainder_column_clamps_into_its_own_cell() {
    let grid = GiCellGrid {
        cells_x: 4,
        cells_y: 1,
        cell_size: 8,
        cell_count: 4,
    };
    // 26 wide: the last cell spans x = 24..=25 and its centre would be 28.
    assert_eq!(gi_cell_center_texel(3, grid, 26, 8), Some((25, 4)));
    assert_eq!(gi_cell_center_texel(2, grid, 26, 8), Some((20, 4)));
    // A target that carries no grid or no extent admits no centre at all.
    assert_eq!(gi_cell_center_texel(0, GiCellGrid::NONE, 26, 8), None);
    assert_eq!(gi_cell_center_texel(0, grid, 0, 8), None);
}

#[test]
fn an_admission_word_of_zero_is_the_default_off_switch() {
    // The publisher writes `gi: [cells_x, cells_y, 0, cell_size]` today, and that
    // one zero word is the whole reason a frame allocates nothing.
    assert_eq!(gi_cell_admission([160, 90, 0, 12]), None);
    assert_eq!(gi_cell_admission([0, 90, 14_400, 12]), None);
    assert_eq!(gi_cell_admission([160, 90, 14_400, 0]), None);
    // A count that does not belong to the grid is a bug, not a grid.
    assert_eq!(gi_cell_admission([160, 90, 14_399, 12]), None);
    assert_eq!(gi_cell_admission([160, 90, 14_401, 12]), None);
    // The record buffer must stay bounded by the same cap the planner uses.
    let over = (MAX_GI_CELLS + 1) as u32;
    assert_eq!(gi_cell_admission([over, 1, over, 1]), None);

    let admitted = gi_cell_admission([160, 90, 14_400, 12]).expect("a complete grid is admitted");
    assert_eq!(
        (
            admitted.cells_x,
            admitted.cells_y,
            admitted.cell_count,
            admitted.cell_size
        ),
        (160, 90, 14_400, 12)
    );
}

#[test]
fn a_background_cell_is_flagged_rather_than_skipped() {
    // The cleared record: no surface, and the flag is what says so. Inferring
    // "background" from a zero position would also reject the world origin.
    let background = GiCellSample::from_record(7, &background_record()).expect("a cleared record");
    assert_eq!(background.cell, 7);
    assert!(!background.valid);
    assert_eq!(background.position, [0.0; 3]);

    let covered = GiCellSample::from_record(
        3,
        &record([1.0, 2.0, 3.0], true, [0.0, 1.0, 0.0], [0.25, 0.5, 0.75]),
    )
    .expect("a covered record");
    assert!(covered.valid);
    assert_eq!(covered.position, [1.0, 2.0, 3.0]);
    assert_eq!(covered.normal, [0.0, 1.0, 0.0]);
    assert_eq!(covered.albedo, [0.25, 0.5, 0.75]);

    // A truncated buffer must not be parsed as a shorter record.
    let short = &record([1.0; 3], true, [0.0; 3], [0.0; 3])[..47];
    assert!(GiCellSample::from_record(0, short).is_none());
}

#[test]
fn a_parsed_sample_builds_the_surface_lighting_consumes() {
    let sample = GiCellSample::from_record(
        0,
        &record([4.0, 5.0, 6.0], true, [0.0, 1.0, 0.0], [0.1, 0.2, 0.3]),
    )
    .expect("record");
    let surface: LightingSurfaceInput = sample.surface_input([0.5, 0.25, 0.125]);
    assert_eq!(surface.position, [4.0, 5.0, 6.0]);
    assert_eq!(surface.normal, [0.0, 1.0, 0.0]);
    assert_eq!(surface.albedo, [0.1, 0.2, 0.3]);
    assert_eq!(surface.ambient, [0.5, 0.25, 0.125]);
}

/// The pass relies on hardware sRGB decode for albedo, exactly like the
/// composite. If the plane's format ever loses its sRGB encoding, both would read
/// a reflectance in the wrong space and no other test here would notice.
#[test]
fn the_albedo_plane_is_srgb_so_the_gpu_decodes_it_once() {
    assert!(COMPOSITE_ALBEDO_FORMAT.is_srgb());
    assert_eq!(
        COMPOSITE_ALBEDO_FORMAT.without_srgb(),
        prism_render_driver::TextureFormat::Rgba8Unorm
    );
    // Position and surface id are already in the space the pass stores.
    assert_eq!(
        COMPOSITE_POSITION_X_FORMAT,
        prism_render_driver::TextureFormat::R32Float
    );
    assert_eq!(
        COMPOSITE_POSITION_Y_FORMAT,
        prism_render_driver::TextureFormat::R32Float
    );
    assert_eq!(
        COMPOSITE_POSITION_Z_FORMAT,
        prism_render_driver::TextureFormat::R32Float
    );
    assert_eq!(
        COMPOSITE_SURFACE_ID_FORMAT,
        prism_render_driver::TextureFormat::R32Uint
    );
    assert!(!COMPOSITE_SURFACE_ID_FORMAT.is_srgb());
    // A half-precision normal plane is not sRGB either; its alpha lane is the
    // coverage mask the background test reads.
    assert_eq!(
        COMPOSITE_NORMAL_FORMAT,
        prism_render_driver::TextureFormat::Rgba16Float
    );
}

/// One record per cell, in cell order, even across several grids.
#[test]
fn a_readback_is_parsed_cell_by_cell() {
    let grid_a = GiCellGrid {
        cells_x: 2,
        cells_y: 1,
        cell_size: 8,
        cell_count: 2,
    };
    let grid_b = GiCellGrid {
        cells_x: 1,
        cells_y: 2,
        cell_size: 8,
        cell_count: 2,
    };
    let mut bytes_a = record([1.0, 0.0, 0.0], true, [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]);
    bytes_a.extend(background_record());
    let mut bytes_b = record([2.0, 0.0, 0.0], true, [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]);
    bytes_b.extend(record(
        [3.0, 0.0, 0.0],
        true,
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ));
    let samples = parse_gi_cell_records(&[grid_a, grid_b], &[bytes_a, bytes_b]);
    assert_eq!(samples.len(), 4);
    assert_eq!(
        samples.iter().map(|sample| sample.cell).collect::<Vec<_>>(),
        vec![0, 1, 0, 1],
        "cell indices restart per grid"
    );
    assert_eq!(
        samples
            .iter()
            .map(|sample| sample.valid)
            .collect::<Vec<_>>(),
        vec![true, false, true, true]
    );
    // A truncated copy yields fewer samples instead of panicking.
    let truncated = parse_gi_cell_records(&[grid_a], &[background_record()]);
    assert_eq!(truncated.len(), 1);
}

// ---------------------------------------------------------------------------
// D2: the real pipeline on the real GBuffer.
// ---------------------------------------------------------------------------

struct GpuFixture {
    runtime: prism_render_runtime::RenderRuntime<prism_render_driver_wgpu::WgpuInstance>,
    target: crate::target::RenderTarget,
    lighting: LightingGpuState<prism_render_driver_wgpu::WgpuInstance>,
}

/// Opens a 16x16 headless target, or `None` when this machine has no physical
/// adapter and `PRISM_REQUIRE_GPU` does not demand one.
fn gpu_fixture() -> Option<GpuFixture> {
    use prism_render_driver::{DeviceType, Extent3d};
    use prism_render_driver_wgpu::WgpuInstance;
    use prism_render_runtime::RenderRuntime;

    let extent = Extent3d::new_2d(16, 16);
    let mut runtime = match RenderRuntime::headless(WgpuInstance::new(), extent) {
        Ok(runtime) => runtime,
        Err(error) => {
            assert!(
                !require_gpu(),
                "PRISM_REQUIRE_GPU=1 but GPU runtime creation failed: {error}"
            );
            eprintln!("SKIPPED gi cell build: {error}");
            return None;
        }
    };
    if !matches!(
        runtime.adapter_info().device_type,
        DeviceType::IntegratedGpu | DeviceType::DiscreteGpu
    ) {
        assert!(
            !require_gpu(),
            "PRISM_REQUIRE_GPU=1 requires a physical GPU, found {:?} ({})",
            runtime.adapter_info().device_type,
            runtime.adapter_info().name
        );
        eprintln!(
            "SKIPPED gi cell build: adapter is {:?} ({})",
            runtime.adapter_info().device_type,
            runtime.adapter_info().name
        );
        return None;
    }
    let target = crate::target::RenderTarget::new(runtime.device(), extent);
    let lighting = LightingGpuState::new(&mut runtime).expect("lighting GPU bundle");
    Some(GpuFixture {
        runtime,
        target,
        lighting,
    })
}

impl GpuFixture {
    /// Publishes `words` as `params.gi`, dispatches one build, reads the records.
    fn dispatch(&self, grid: GiCellGrid, words: [u32; 4]) -> Vec<u8> {
        use prism_render_driver::{CommandEncoder, ComputeCommand};

        let bundle = self.lighting.bundle.current();
        self.runtime
            .queue()
            .write_buffer(bundle.params, PARAM_BYTES - 32, bytes_of(&words));
        let cells = self
            .lighting
            .gi_cell_build_target(&self.target, &self.runtime, grid)
            .expect("the admitted grid owns a cell target");
        assert_eq!(cells.bytes, gi_cell_bytes(grid));
        let mut encoder = CommandEncoder::new();
        encoder.push_compute_pass(
            Some("prism-test-gi-cell-build".into()),
            vec![
                ComputeCommand::SetPipeline(cells.pipeline),
                ComputeCommand::SetBindGroup {
                    index: 0,
                    bind_group: cells.bind_group,
                    dynamic_offsets: Vec::new(),
                },
                ComputeCommand::Dispatch {
                    x: cells.dispatch[0],
                    y: 1,
                    z: 1,
                },
            ],
        );
        self.runtime.queue().submit(&[encoder.finish()]);
        assert!(
            self.runtime.wait_idle(),
            "the cell build pass completes on the GPU"
        );
        self.runtime
            .queue()
            .read_buffer(cells.cells, cells.bytes)
            .expect("cell records read back")
    }

    /// Publishes the complete admission word and parses the records.
    fn build(&self, grid: GiCellGrid) -> Vec<GiCellSample> {
        let words = [grid.cells_x, grid.cells_y, grid.cell_count, grid.cell_size];
        let bytes = self.dispatch(grid, words);
        let samples = parse_gi_cell_records(&[grid], &[bytes]);
        assert_eq!(
            samples.len() as u32,
            grid.cell_count,
            "every admitted cell owns one record"
        );
        samples
    }
}

/// A cell_size of 1 makes each cell exactly one texel, so the pass's sample must
/// equal the texel the fixture wrote — including a texel it must reject.
#[test]
fn the_gpu_builds_one_sample_per_cell_centre() {
    let Some(fixture) = gpu_fixture() else {
        return;
    };
    let grid = GiCellGrid::for_extent(16, 16);
    assert_eq!((grid.cell_size, grid.cell_count), (1, 256));

    let mut expected = Vec::with_capacity(256);
    for y in 0..16u32 {
        for x in 0..16u32 {
            let surface = LightingSurfaceInput {
                position: [x as f32, y as f32, 3.0],
                normal: [0.0, 1.0, 0.0],
                albedo: [0.2, 0.5, 0.8],
                ambient: [0.0; 3],
            };
            // One cleared texel: the pass must report it as background rather
            // than as a surface at the origin.
            let surface_id = if (x, y) == (5, 7) { u32::MAX } else { 7 };
            expected.push(write_lighting_test_gbuffer_pixel(
                fixture.runtime.queue(),
                &fixture.target,
                x,
                y,
                surface,
                surface_id,
            ));
        }
    }

    let samples = fixture.build(grid);
    for (index, sample) in samples.iter().enumerate() {
        let x = index as u32 % 16;
        let y = index as u32 / 16;
        assert_eq!(sample.cell, index as u32);
        if (x, y) == (5, 7) {
            assert!(!sample.valid, "a cleared texel must be a background cell");
            continue;
        }
        assert!(sample.valid, "cell {index} covers a written texel");
        let want = expected[index];
        for axis in 0..3 {
            assert!(
                (sample.position[axis] - want.position[axis]).abs() <= 1.0e-4,
                "cell {index} position axis {axis}: {} vs {}",
                sample.position[axis],
                want.position[axis]
            );
            assert!(
                (sample.albedo[axis] - want.albedo[axis]).abs() <= 1.0e-4,
                "cell {index} albedo axis {axis}: {} vs {} (the sRGB plane must be \
                 decoded by hardware, exactly once)",
                sample.albedo[axis],
                want.albedo[axis]
            );
        }
        assert_eq!(sample.normal, [0.0, 1.0, 0.0]);
    }
}

/// The default frame publishes `gi.z == 0`. The pass still exists and can even be
/// dispatched, and its only observable effect is that it writes nothing: every
/// record stays cleared. That is what makes "admission off" bit-identical rather
/// than merely "not recorded".
#[test]
fn a_zero_admission_word_writes_no_cell() {
    let Some(fixture) = gpu_fixture() else {
        return;
    };
    let grid = GiCellGrid::for_extent(16, 16);
    // The buffer is still sized for the planned grid; no cell is admitted.
    assert_eq!(
        gi_cell_admission([grid.cells_x, grid.cells_y, 0, grid.cell_size]),
        None
    );
    let bytes = fixture.dispatch(grid, [grid.cells_x, grid.cells_y, 0, grid.cell_size]);
    assert_eq!(bytes.len() as u64, gi_cell_bytes(grid));
    assert!(
        bytes.iter().all(|byte| *byte == 0),
        "a frame with admission off must leave every record cleared"
    );
    assert!(
        parse_gi_cell_records(&[grid], &[bytes])
            .iter()
            .all(|sample| !sample.valid),
        "and every parsed cell must stay a background cell"
    );
}

/// A coarse grid must sample each cell's centre, not its origin: with
/// cell_size 2 the two differ by one texel per axis and every cell would read the
/// wrong surface if the rule regressed.
#[test]
fn a_coarse_grid_samples_the_cell_centre_not_the_corner() {
    let Some(fixture) = gpu_fixture() else {
        return;
    };
    let grid = GiCellGrid {
        cells_x: 8,
        cells_y: 8,
        cell_size: 2,
        cell_count: 64,
    };
    for y in 0..16u32 {
        for x in 0..16u32 {
            write_lighting_test_gbuffer_pixel(
                fixture.runtime.queue(),
                &fixture.target,
                x,
                y,
                LightingSurfaceInput {
                    // A distinct height per texel: the sample's z says exactly
                    // which texel the pass read.
                    position: [x as f32, y as f32, 1.0 + (x + 16 * y) as f32],
                    normal: [0.0, 1.0, 0.0],
                    albedo: [0.0, 0.0, 0.0],
                    ambient: [0.0; 3],
                },
                3,
            );
        }
    }

    let samples = fixture.build(grid);
    for sample in samples {
        let cell = sample.cell;
        let (want_x, want_y) = gi_cell_center_texel(cell, grid, 16, 16).expect("cell centre");
        assert!(sample.valid);
        assert_eq!(
            sample.position,
            [
                want_x as f32,
                want_y as f32,
                1.0 + (want_x + 16 * want_y) as f32
            ],
            "cell {cell} must read texel ({want_x}, {want_y}), its centre"
        );
        // The corner of the cell is a different texel, so this equality is only
        // satisfied by the centre rule.
        assert_ne!(
            sample.position,
            [
                (2 * (cell % 8)) as f32,
                (2 * (cell / 8)) as f32,
                1.0 + (2 * (cell % 8) + 32 * (cell / 8)) as f32
            ],
            "cell {cell} must not read its origin texel"
        );
    }
}

/// The non-blocking half: one copy in flight, published as a sticky reading while
/// it stays valid, and no reading at all until one completes.
#[test]
fn the_async_readback_publishes_one_cell_reading() {
    let Some(fixture) = gpu_fixture() else {
        return;
    };
    let grid = GiCellGrid::for_extent(16, 16);
    // Only texel (0, 0) carries a surface; every other texel is unwritten, so its
    // normal alpha is zero and the pass must report it as background.
    write_lighting_test_gbuffer_pixel(
        fixture.runtime.queue(),
        &fixture.target,
        0,
        0,
        LightingSurfaceInput {
            position: [7.0, 8.0, 9.0],
            normal: [0.0, 1.0, 0.0],
            albedo: [1.0, 1.0, 1.0],
            ambient: [0.0; 3],
        },
        5,
    );
    let generation = fixture.runtime.device_generation();
    // No copy has been requested yet, so there is nothing to publish.
    assert!(fixture.lighting.poll_gi_cells(generation).is_none());

    fixture.dispatch(
        grid,
        [grid.cells_x, grid.cells_y, grid.cell_count, grid.cell_size],
    );
    // Re-admitting the cached target is what queues it for this frame's request.
    fixture
        .lighting
        .gi_cell_build_target(&fixture.target, &fixture.runtime, grid)
        .expect("the cached grid still owns a target");
    fixture.lighting.request_gi_cell_readback(&fixture.runtime);

    let mut published = None;
    for _ in 0..200 {
        if let Some(samples) = fixture.lighting.poll_gi_cells(generation) {
            published = Some(samples);
            break;
        }
        assert!(fixture.runtime.wait_idle());
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let samples = published.expect("the GPU publishes one cell reading");
    assert_eq!(samples.len(), grid.cell_count as usize);
    assert!(samples[0].valid, "texel (0, 0) carries a surface");
    assert_eq!(samples[0].position, [7.0, 8.0, 9.0]);
    assert!(
        samples[1..].iter().all(|sample| !sample.valid),
        "unwritten texels are background cells"
    );
    // A device generation change invalidates the reading instead of serving bytes
    // from a device that no longer exists.
    assert!(fixture
        .lighting
        .poll_gi_cells(generation.wrapping_add(1))
        .is_none());
}
