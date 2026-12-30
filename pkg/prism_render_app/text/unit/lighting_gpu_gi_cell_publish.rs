// Publishing screen cells as GI receivers: one receiver per planned cell, one
// identity per world point, and one frame of radiance per receiver.
//
// Evidence level D1 (identity quantisation, publication order, the admission
// word) and D2 (physical GPU: two frames, one material and one cell, read back
// from the real GI output buffer).
//
// The material half of the D2 test is the "off" control: the same fixture runs
// the cell path and the pre-existing per-material path, and the material frame
// must publish exactly the bytes the pre-cell path published — that is how
// "default off is bit for bit unchanged" is demonstrated on hardware instead of
// by argument.

use super::{
    gi_cell_bytes, gi_cell_surface_id, parse_gi_cell_records, GiCellGrid, GiCellSample, GiViewKey,
    GI_CELL_RECORD_BYTES, GI_CELL_WORKGROUP_X, GI_HISTORY_SLOT_BYTES,
    GiCellSurfaces, LightingGpuState, GI_CELL_NO_SURFACE_ID, GI_CANDIDATES_PER_SURFACE,
    GI_MAX_RAYS_PER_CELL, GI_OUTPUT_SLOT_BYTES, LIGHTING_PARAMS_BYTES, MAX_GI_CELLS,
};
use crate::lighting::{
    ExtractedLightingInputs, LightingReceiverFootprints, LightingSurfaceInput,
};
use crate::tests::{require_gpu, write_lighting_test_gbuffer_pixel};
use crate::LightingTriangleRadiance;
use bytemuck::bytes_of;
use prism_render_architecture::lighting::contract::{
    GiCandidateSource, LightingPlan, RecipeId, Tier,
};
use prism_render_architecture::lighting::raygen::SurfaceRayGenDifferential;
use prism_render_architecture::ray_scene::{Bvh, BvhBuildConfig, GpuBvhBuffers, Triangle};
use prism_render_architecture::ray_scene::TRIANGLE_WORDS;
use prism_render_driver as rhi;
use prism_render_driver::{RenderQueue, Extent3d};
use prism_render_driver_wgpu::WgpuInstance;
use prism_render_runtime::RenderRuntime;
use std::sync::Arc;

/// The `params.gi` word is the last-but-one `vec4` of the uniform: the record is
/// `counts, flags, stylized, gi, cull`.
const GI_WORD_OFFSET: u64 = LIGHTING_PARAMS_BYTES - 32;
/// One candidate record (`GiCandidate` = four `vec4<f32>` words).
const CANDIDATE_RECORD_BYTES: usize = 64;

fn plan() -> LightingPlan {
    LightingPlan {
        tier: Tier::Balanced,
        recipes: vec![RecipeId::SpecializedDeterministic, RecipeId::WorldRestir],
        candidate_source: GiCandidateSource::SoftwareBvhGpu,
        partition: Default::default(),
        budget: Default::default(),
        rejected: Vec::new(),
    }
}

/// A packed scene is only needed for its receiver ids and ray budget; these
/// tests supply the candidate runs themselves instead of dispatching a trace.
fn scene(ids: Vec<u64>, rays_per_surface: u32) -> crate::LightingTraceSceneInput {
    let triangles: Vec<_> = (0..4)
        .map(|index| {
            let z = -(index as f32);
            Triangle::new(
                [-1.0, -1.0, z - 5.0],
                [1.0, -1.0, z - 5.0],
                [0.0, 1.0, z + 1.0],
                17 + index as u32,
            )
        })
        .collect();
    let bvh = Bvh::build_with(
        &triangles,
        BvhBuildConfig {
            max_leaf_primitives: 1,
            ..BvhBuildConfig::default()
        },
    );
    let packed = GpuBvhBuffers::from_bvh(&bvh);
    let radiance: Arc<[_]> = packed
        .triangles
        .chunks_exact(TRIANGLE_WORDS)
        .map(|triangle| LightingTriangleRadiance {
            primitive_id: triangle[9],
            rgb: [1.0; 3],
        })
        .collect::<Vec<_>>()
        .into();
    crate::LightingTraceSceneInput::new(
        Arc::new(packed),
        ids,
        LightingReceiverFootprints::Explicit(Arc::from(vec![
            None::<SurfaceRayGenDifferential>;
            rays_per_surface as usize
        ])),
        rays_per_surface,
        0.001,
        20.0,
        radiance,
        1,
    )
}

fn surface(position: [f32; 3], albedo: [f32; 3]) -> LightingSurfaceInput {
    LightingSurfaceInput {
        position,
        normal: [0.0, 0.0, 1.0],
        albedo,
        ambient: [0.0; 3],
    }
}

/// One candidate run per receiver where every candidate sits one unit along the
/// receiver normal, so the cosine is exactly one and the GI output of every slot
/// reduces to `albedo * radiance / PI` with a reservoir weight of one.
fn candidate_table(shots: &[([f32; 3], [f32; 3])], per_surface: usize) -> Vec<u8> {
    let radiance = [1.0f32, 0.5, 0.25];
    let mut bytes = Vec::with_capacity(shots.len() * per_surface * CANDIDATE_RECORD_BYTES);
    for (position, normal) in shots {
        for _ in 0..per_surface {
            let candidate = [
                position[0] + normal[0],
                position[1] + normal[1],
                position[2] + normal[2],
            ];
            for word in [
                [candidate[0], candidate[1], candidate[2], 1.0],
                [0.0, 0.0, 0.0, 1.0],
                [radiance[0], radiance[1], radiance[2], 0.5],
                [1.0, 0.0, 0.0, 0.0],
            ] {
                for value in word {
                    bytes.extend_from_slice(&value.to_ne_bytes());
                }
            }
        }
    }
    bytes
}

fn sample(cell: u32, position: [f32; 3], albedo: [f32; 3], valid: bool) -> GiCellSample {
    GiCellSample {
        cell,
        position,
        normal: [0.0, 0.0, 1.0],
        albedo,
        valid,
    }
}

#[test]
fn the_cell_identity_follows_the_world_point_not_the_slot() {
    let point = [0.5, 0.25, -1.5];
    // Same world point, therefore same identity, no matter which cell index
    // sampled it: renumbering cells keeps the accumulation of a receiver.
    assert_eq!(gi_cell_surface_id(point), gi_cell_surface_id(point));
    // One millimetre is the quantum: half of it rounds onto the same word, a
    // whole millimetre lands on the next one.
    let near = [point[0] + 0.0004, point[1], point[2]];
    assert_eq!(gi_cell_surface_id(near), gi_cell_surface_id(point));
    for moved in [
        [point[0] + 0.001, point[1], point[2]],
        [point[0], point[1] + 0.001, point[2]],
        [point[0], point[1], point[2] + 0.001],
    ] {
        assert_ne!(gi_cell_surface_id(moved), gi_cell_surface_id(point));
    }
    // A real receiver never publishes the background identity, so a background
    // slot can never blend with it.
    assert_ne!(gi_cell_surface_id(point), GI_CELL_NO_SURFACE_ID);
    assert_ne!(gi_cell_surface_id([0.0; 3]), GI_CELL_NO_SURFACE_ID);
    // A runaway coordinate stays an identity instead of becoming a NaN.
    assert_ne!(gi_cell_surface_id([f32::MAX; 3]), GI_CELL_NO_SURFACE_ID);
}

#[test]
fn two_cells_over_one_world_point_publish_one_identity() {
    let grid = GiCellGrid::for_extent(4, 1);
    assert_eq!(grid.cell_count, 4);
    let point = [0.125, -0.5, 2.0];
    let samples: Vec<_> = (0..grid.cell_count)
        .map(|cell| sample(cell, point, [0.5; 3], true))
        .collect();
    let cells = GiCellSurfaces::from_samples(&samples, grid).expect("the reading matches the grid");
    assert_eq!(cells.surface_ids.len(), grid.cell_count as usize);
    // Four slots, one identity: the world point is the identity and the cell
    // index is only the slot it happens to occupy this frame.
    for id in &cells.surface_ids {
        assert_eq!(*id, gi_cell_surface_id(point));
    }
    // A neighbouring cell one millimetre away is a different receiver.
    let mut moved = samples.clone();
    moved[3].position = [point[0] + 0.001, point[1], point[2]];
    let moved = GiCellSurfaces::from_samples(&moved, grid).expect("the reading matches the grid");
    assert_ne!(moved.surface_ids[3], cells.surface_ids[3]);
    assert_eq!(moved.surface_ids[0], cells.surface_ids[0]);
}

#[test]
fn a_background_cell_keeps_its_slot_and_publishes_no_identity() {
    let grid = GiCellGrid::for_extent(2, 2);
    assert_eq!(grid.cell_count, 4);
    let mut samples: Vec<_> = (0..grid.cell_count)
        .map(|cell| sample(cell, [cell as f32, 0.0, 1.0], [0.25; 3], true))
        .collect();
    samples[1].valid = false;
    samples[1].albedo = [0.0; 3];
    let cells = GiCellSurfaces::from_samples(&samples, grid).expect("the reading matches the grid");
    // Compacting the table would shift cell 2 onto cell 1's slot and put its
    // radiance on the background pixel.
    assert_eq!(cells.surfaces.len(), grid.cell_count as usize);
    assert_eq!(cells.surface_ids[1], GI_CELL_NO_SURFACE_ID);
    assert_eq!(cells.surfaces[1].albedo, [0.0; 3]);
    assert_eq!(cells.surfaces[1].normal, [0.0, 1.0, 0.0]);
    assert_eq!(cells.surfaces[1].position, [0.0; 3]);
    // Its neighbours are untouched.
    assert_eq!(cells.surface_ids[2], gi_cell_surface_id([2.0, 0.0, 1.0]));
    assert_eq!(cells.surfaces[2].albedo, [0.25; 3]);
    // A stale table (a resize) is refused instead of published onto this grid.
    assert!(GiCellSurfaces::from_samples(&samples[..3], grid).is_none());
    assert!(GiCellSurfaces::from_samples(&[], GiCellGrid::NONE).is_none());
}

/// The candidate table is priced by the cell ray budget, so a cell frame writes
/// four runs per receiver instead of a material frame's sixty-four.
#[test]
fn a_cell_frame_prices_four_rays_per_receiver() {
    assert_eq!(GI_MAX_RAYS_PER_CELL, 4);
    assert_eq!(GI_CANDIDATES_PER_SURFACE, 64);
    let grid = GiCellGrid::for_extent(16, 16);
    assert_eq!(grid.cell_count, 256);
    assert!(grid.cell_count as u64 <= MAX_GI_CELLS as u64);
    let cells = GiCellSurfaces::from_samples(
        &(0..grid.cell_count)
            .map(|cell| sample(cell, [cell as f32, 0.0, 1.0], [0.5; 3], true))
            .collect::<Vec<_>>(),
        grid,
    )
    .expect("the reading matches the grid");
    assert_eq!(
        cells.surfaces.len() * GI_MAX_RAYS_PER_CELL as usize,
        1024,
        "a 16x16 cell frame traces 1024 rays, not 16384"
    );
    assert_eq!(gi_cell_bytes(grid), 256 * 48);
    assert_eq!(GI_OUTPUT_SLOT_BYTES, 16);
}

struct GpuFixture {
    runtime: RenderRuntime<WgpuInstance>,
    target: crate::target::RenderTarget,
    lighting: LightingGpuState<WgpuInstance>,
}

/// Opens a 16x16 headless target, or `None` when this machine has no physical
/// adapter and `PRISM_REQUIRE_GPU` does not demand one.
fn gpu_fixture() -> Option<GpuFixture> {
    let extent = Extent3d::new_2d(16, 16);
    let mut runtime = match RenderRuntime::headless(WgpuInstance::new(), extent) {
        Ok(runtime) => runtime,
        Err(error) => {
            assert!(
                !require_gpu(),
                "PRISM_REQUIRE_GPU=1 but the GPU runtime failed: {error}"
            );
            eprintln!("SKIPPED gi cell publish: {error}");
            return None;
        }
    };
    if !matches!(
        runtime.adapter_info().device_type,
        rhi::DeviceType::IntegratedGpu | rhi::DeviceType::DiscreteGpu
    ) {
        assert!(
            !require_gpu(),
            "PRISM_REQUIRE_GPU=1 requires a physical GPU, found {:?}",
            runtime.adapter_info().device_type
        );
        eprintln!("SKIPPED gi cell publish: non-hardware adapter");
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
    fn read(&self, buffer: rhi::BufferId, size: u64) -> Vec<u8> {
        let mut ticket = self
            .runtime
            .queue()
            .request_buffer_readback(
                &[rhi::BufferReadbackRange {
                    buffer,
                    offset: 0,
                    size,
                }],
                size,
            )
            .expect("the buffer is readable");
        assert!(self.runtime.wait_idle(), "the readback completes");
        let mut ranges = ticket
            .try_complete()
            .expect("readback ticket")
            .expect("readback result");
        assert_eq!(ranges.len(), 1, "one range in, one range out");
        ranges.pop().expect("one range")
    }

    /// Publishes `params.gi` and dispatches one cell build over `grid`.
    fn build_cells(&self, grid: GiCellGrid) -> Vec<GiCellSample> {
        self.runtime.queue().write_buffer(
            self.lighting.bundle.current().params,
            GI_WORD_OFFSET,
            bytes_of(&[grid.cells_x, grid.cells_y, grid.cell_count, grid.cell_size]),
        );
        let cells = self
            .lighting
            .gi_cell_build_target(&self.target, &self.runtime, grid)
            .expect("the admitted grid owns a cell target");
        let mut encoder = rhi::CommandEncoder::new();
        encoder.push_compute_pass(
            Some("prism-test-gi-cell-build".into()),
            vec![
                rhi::ComputeCommand::SetPipeline(cells.pipeline),
                rhi::ComputeCommand::SetBindGroup {
                    index: 0,
                    bind_group: cells.bind_group,
                    dynamic_offsets: Vec::new(),
                },
                rhi::ComputeCommand::Dispatch {
                    x: cells.dispatch[0],
                    y: cells.dispatch[1],
                    z: cells.dispatch[2],
                },
            ],
        );
        self.runtime.queue().submit(&[encoder.finish()]);
        assert!(self.runtime.wait_idle(), "the cell build completes");
        let records = self.read(cells.cells, cells.bytes);
        let samples = parse_gi_cell_records(&[grid], &[records]);
        assert_eq!(samples.len(), grid.cell_count as usize);
        samples
    }

    /// Publishes the candidate runs and dispatches this frame's GI recipe,
    /// returning the first `slots` GI slots.
    fn dispatch_gi(&self, shots: &[([f32; 3], [f32; 3])], per_surface: usize, slots: usize) -> Vec<u8> {
        let pass = self.lighting.pass(&plan()).expect("the frame is prepared");
        self.runtime
            .queue()
            .write_buffer(pass.candidates, 0, &candidate_table(shots, per_surface));
        let mut encoder = rhi::CommandEncoder::new();
        encoder.push_compute_pass(
            Some("prism-test-gi-dispatch".into()),
            vec![
                rhi::ComputeCommand::SetPipeline(pass.gi_pipeline),
                rhi::ComputeCommand::SetBindGroup {
                    index: 0,
                    bind_group: pass.gi_bind_group,
                    dynamic_offsets: Vec::new(),
                },
                rhi::ComputeCommand::Dispatch {
                    x: pass.workgroups,
                    y: 1,
                    z: 1,
                },
            ],
        );
        self.runtime.queue().submit(&[encoder.finish()]);
        assert!(self.runtime.wait_idle(), "the GI recipe completes");
        self.read(pass.gi_output, slots as u64 * GI_OUTPUT_SLOT_BYTES)
    }

    /// Dispatches this frame's temporal blend over the view's lane.
    fn blend(&self, view: GiViewKey, surfaces: u32) {
        let pass = self
            .lighting
            .temporal_pass_for_view(view, surfaces)
            .expect("the view owns a temporal lane");
        let mut encoder = rhi::CommandEncoder::new();
        encoder.push_compute_pass(
            Some("prism-test-gi-cell-temporal".into()),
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
        self.runtime.queue().submit(&[encoder.finish()]);
        assert!(self.runtime.wait_idle(), "the blend completes on the GPU");
    }

    /// The temporal history slot the view's lane published for `index`.
    fn history_full(&self, view: GiViewKey, surfaces: u32, index: u64) -> [u32; 4] {
        let pass = self
            .lighting
            .temporal_pass_for_view(view, surfaces)
            .expect("the view owns a temporal lane");
        let bytes = self.read(pass.history, (index + 1) * GI_HISTORY_SLOT_BYTES);
        let slot = &bytes[index as usize * GI_HISTORY_SLOT_BYTES as usize..];
        [
            u32::from_le_bytes(slot[16..20].try_into().expect("id low word")),
            u32::from_le_bytes(slot[20..24].try_into().expect("id high word")),
            u32::from_le_bytes(slot[24..28].try_into().expect("sample word")),
            u32::from_le_bytes(slot[28..32].try_into().expect("valid word")),
        ]
    }

    /// The `candidate_range.zw` word of one published surface, polled.
    fn read_surface_identity(&self, index: usize) -> [u32; 2] {
        let size = (index as u64 + 1) * 80;
        let mut ticket = self
            .runtime
            .queue()
            .request_buffer_readback(
                &[rhi::BufferReadbackRange {
                    buffer: self.lighting.bundle.current().surfaces,
                    offset: 0,
                    size,
                }],
                size,
            )
            .expect("the surfaces buffer is readable");
        for _ in 0..200 {
            assert!(self.runtime.wait_idle(), "the readback completes");
            if let Some(mut ranges) = ticket.try_complete().expect("readback ticket") {
                let bytes = ranges.pop().expect("one range");
                let slot = &bytes[index * 80..];
                return bytemuck::pod_read_unaligned(&slot[64..72]);
            }
        }
        panic!("the surfaces readback never completed");
    }

    /// The admission word the frame actually published.
    fn gi_word(&self) -> [u32; 4] {
        let bytes = self.read(self.lighting.bundle.current().params, LIGHTING_PARAMS_BYTES);
        bytemuck::pod_read_unaligned(&bytes[GI_WORD_OFFSET as usize..][..16])
    }
}

fn slot(bytes: &[u8], index: usize) -> [f32; 4] {
    bytemuck::pod_read_unaligned(&bytes[index * 16..][..16])
}

fn assert_close(actual: [f32; 4], expected: [f32; 4], context: &str, tolerance: f32) {
    for axis in 0..3 {
        assert!(
            (actual[axis] - expected[axis]).abs() <= tolerance,
            "{context}: axis {axis} was {} but should be {} ({actual:?} vs {expected:?})",
            actual[axis],
            expected[axis]
        );
    }
}

/// The D2 acceptance: a cell frame publishes its cells, and the material frame
/// that replaces it publishes exactly the bytes the pre-cell path published.
#[test]
fn the_cell_frame_publishes_its_cells_and_the_material_frame_is_bit_identical() {
    let Some(fixture) = gpu_fixture() else {
        return;
    };
    let grid = GiCellGrid::for_extent(16, 16);
    assert_eq!(grid.cell_count, 256);
    assert_eq!(grid.cell_size, 1);

    // Two receiver texels; every other cell is background.
    let left = write_lighting_test_gbuffer_pixel(
        fixture.runtime.queue(),
        &fixture.target,
        0,
        0,
        surface([0.0, 0.0, 0.0], [0.8, 0.2, 0.2]),
        7,
    );
    let right = write_lighting_test_gbuffer_pixel(
        fixture.runtime.queue(),
        &fixture.target,
        1,
        0,
        surface([0.5, 0.0, 0.0], [0.2, 0.8, 0.2]),
        9,
    );

    // The material control frame: one receiver per material surface.
    let material_inputs = ExtractedLightingInputs {
        surfaces: vec![left, right],
        surface_material_indices: vec![0, 1],
        trace_scene: Some(scene(vec![11, 22], GI_CANDIDATES_PER_SURFACE as u32)),
        ..Default::default()
    };
    let material_shots = [(left.position, left.normal), (right.position, right.normal)];
    fixture
        .lighting
        .prepare(&plan(), &material_inputs, 1, &fixture.runtime)
        .expect("the material frame prepares");
    assert_eq!(
        fixture.gi_word(),
        [grid.cells_x, grid.cells_y, 0, grid.cell_size],
        "the material frame keeps every material slot: the admission word is zero"
    );
    let material_first = fixture.dispatch_gi(&material_shots, GI_CANDIDATES_PER_SURFACE, 2);
    let material_red = slot(&material_first, 0);
    let material_green = slot(&material_first, 1);
    assert!(material_red[0] > material_red[1]);
    assert!(material_green[1] > material_green[0]);

    // The cell frame: the same scene, but the receivers are the cells.
    let samples = fixture.build_cells(grid);
    let cells = GiCellSurfaces::from_samples(&samples, grid).expect("the reading matches the grid");
    assert!(cells.surfaces[0].albedo[0] > cells.surfaces[0].albedo[1]);
    assert!(cells.surfaces[1].albedo[1] > cells.surfaces[1].albedo[0]);
    assert!(!samples[2].valid, "an untouched texel is a background cell");
    let cell_inputs = ExtractedLightingInputs {
        surfaces: vec![left, right],
        surface_material_indices: vec![0, 1],
        trace_scene: material_inputs
            .trace_scene
            .as_ref()
            .map(|scene| scene.with_cell_receivers(cells.surface_ids.clone(), GI_MAX_RAYS_PER_CELL)),
        ..Default::default()
    };
    fixture
        .lighting
        .prepare_with_gi_cells(&plan(), &cell_inputs, Some(&cells), false, 2, &fixture.runtime)
        .expect("the cell frame prepares");
    assert_eq!(
        fixture.gi_word(),
        [grid.cells_x, grid.cells_y, grid.cell_count, grid.cell_size],
        "the cell frame admits the grid it published"
    );
    let cell_shots: Vec<_> = cells
        .surfaces
        .iter()
        .map(|receiver| (receiver.position, receiver.normal))
        .collect();
    let cell_frame = fixture.dispatch_gi(&cell_shots, GI_MAX_RAYS_PER_CELL as usize, 256);
    assert_eq!(cell_frame.len(), 256 * GI_OUTPUT_SLOT_BYTES as usize);
    // Cell 0 is the red receiver, cell 1 the green one: same candidate radiance,
    // different reflectance, therefore different GI.
    let red = slot(&cell_frame, 0);
    let green = slot(&cell_frame, 1);
    assert!(red[0] > red[1], "cell 0 stays the red receiver: {red:?}");
    assert!(green[1] > green[0], "cell 1 stays the green receiver: {green:?}");
    assert!(red[0] > 0.0 && green[1] > 0.0, "both receivers are lit");
    assert!(
        (red[0] - green[0]).abs() > 1.0e-3,
        "different cells carry different GI: {red:?} vs {green:?}"
    );
    // The per-cell GI is the per-material GI of the same surface: the slot
    // mapping changed, the arithmetic did not. The two paths read the same
    // GBuffer texel through different decoders — the CPU fixture's exact sRGB
    // decode and the shader's `pow(2.4)` — which is worth about 1e-4 here, so the
    // cross-path comparison is toleranced while the per-cell value below is
    // checked against the published reflectance itself.
    assert_close(red, material_red, "cell 0", 2.0e-4);
    assert_close(green, material_green, "cell 1", 2.0e-4);
    let radiance = [1.0f32, 0.5, 0.25];
    let albedo = cells.surfaces[0].albedo;
    assert_close(
        red,
        [
            albedo[0] * radiance[0] / core::f32::consts::PI,
            albedo[1] * radiance[1] / core::f32::consts::PI,
            albedo[2] * radiance[2] / core::f32::consts::PI,
            1.0,
        ],
        "cell 0 = albedo * radiance / PI",
        1.0e-4,
    );
    // A background cell publishes no radiance.
    assert_eq!(
        slot(&cell_frame, 2),
        [0.0, 0.0, 0.0, 1.0],
        "a background cell is dark"
    );

    // Back to the material path: byte for byte the first material frame, and the
    // tail the cell frame published is zeroed instead of left looking like data.
    fixture
        .lighting
        .prepare(&plan(), &material_inputs, 3, &fixture.runtime)
        .expect("the material frame prepares again");
    assert_eq!(
        fixture.gi_word(),
        [grid.cells_x, grid.cells_y, 0, grid.cell_size],
        "the material frame returns to zero admitted cells"
    );
    let material_second = fixture.dispatch_gi(&material_shots, GI_CANDIDATES_PER_SURFACE, 256);
    assert_eq!(
        &material_second[..2 * GI_OUTPUT_SLOT_BYTES as usize],
        &material_first[..],
        "the material path publishes the same bytes before and after a cell frame"
    );
    for index in 2..256 {
        assert_eq!(
            slot(&material_second, index),
            [0.0, 0.0, 0.0, 0.0],
            "slot {index} kept the cell frame's radiance"
        );
    }
}

/// The frame graph only records the cell pass when the frame publishes cells:
/// the dispatcher reads the prepared record, not the opt-in resource, so a
/// material frame in a cell-enabled world still records nothing.
#[test]
fn the_cell_pass_is_recorded_only_for_a_cell_frame() {
    let Some(fixture) = gpu_fixture() else {
        return;
    };
    let grid = GiCellGrid::for_extent(16, 16);
    let left = write_lighting_test_gbuffer_pixel(
        fixture.runtime.queue(),
        &fixture.target,
        0,
        0,
        surface([0.0, 0.0, 0.0], [0.8, 0.2, 0.2]),
        7,
    );
    let samples = fixture.build_cells(grid);
    let cells = GiCellSurfaces::from_samples(&samples, grid).expect("the reading matches the grid");

    let material_inputs = ExtractedLightingInputs {
        surfaces: vec![left],
        surface_material_indices: vec![0],
        trace_scene: Some(scene(vec![11], GI_CANDIDATES_PER_SURFACE as u32)),
        ..Default::default()
    };
    fixture
        .lighting
        .prepare(&plan(), &material_inputs, 1, &fixture.runtime)
        .expect("the material frame prepares");
    assert!(
        fixture
            .lighting
            .gi_cell_build_dispatch(&fixture.target, &fixture.runtime)
            .is_none(),
        "a material frame admits no cell, so it records no cell build pass"
    );

    let cell_inputs = ExtractedLightingInputs {
        surfaces: vec![left],
        surface_material_indices: vec![0],
        trace_scene: material_inputs
            .trace_scene
            .as_ref()
            .map(|scene| scene.with_cell_receivers(cells.surface_ids.clone(), GI_MAX_RAYS_PER_CELL)),
        ..Default::default()
    };
    fixture
        .lighting
        .prepare_with_gi_cells(&plan(), &cell_inputs, Some(&cells), false, 2, &fixture.runtime)
        .expect("the cell frame prepares");
    let dispatch = fixture
        .lighting
        .gi_cell_build_dispatch(&fixture.target, &fixture.runtime)
        .expect("a cell frame records the cell build pass");
    assert_eq!(
        dispatch.dispatch,
        [grid.cell_count.div_ceil(GI_CELL_WORKGROUP_X), 1, 1],
        "one invocation per cell, 64 per workgroup"
    );
    assert_eq!(dispatch.bytes, gi_cell_bytes(grid));
    assert_eq!(dispatch.bytes, 256 * GI_CELL_RECORD_BYTES);

    // An opt-out frame in the same world is a material frame again: no pass.
    fixture
        .lighting
        .prepare(&plan(), &material_inputs, 3, &fixture.runtime)
        .expect("the material frame prepares");
    assert!(
        fixture
            .lighting
            .gi_cell_build_dispatch(&fixture.target, &fixture.runtime)
            .is_none(),
        "switching the receiver set back to materials drops the cell pass"
    );
}

/// The temporal invariant the receipt asks for: a cell's history is matched by
/// the identity of its world point, so three frames of one camera accumulate,
/// and the frame after the point moves starts over.
#[test]
fn a_cell_keeps_its_history_until_its_world_point_moves() {
    let Some(fixture) = gpu_fixture() else {
        return;
    };
    let grid = GiCellGrid::for_extent(16, 16);
    let view = GiViewKey::new(
        prism_ecs::prelude::Entity::from_bits((1u64 << 32) | 5).expect("entity"),
        11,
    );
    let radiance = [1.0f32, 2.0, 4.0, 1.0];

    let mut cells_id = 0u64;
    let mut published = Vec::new();
    for (frame, position) in [1u64, 2, 3].into_iter().zip([[0.0f32; 3]; 3]) {
        let cells = cell_table(grid, position);
        cells_id = cells.surface_ids[0];
        let inputs = ExtractedLightingInputs {
            surfaces: vec![surface(position, [0.5, 0.5, 0.5])],
            surface_material_indices: vec![0],
            trace_scene: Some(scene(cells.surface_ids.clone(), GI_MAX_RAYS_PER_CELL)),
            ..Default::default()
        };
        fixture
            .lighting
            .prepare_with_gi_cells(&plan(), &inputs, Some(&cells), false, frame, &fixture.runtime)
            .expect("the cell frame prepares");
        // Production order: the lanes are reconciled against the bundle the
        // frame just published, so a bundle swap cannot leave a lane bound to
        // the previous one.
        fixture.lighting.prepare_view_lanes(&[view], &fixture.runtime);
        let output = fixture
            .lighting
            .pass_for_view(&plan(), view)
            .expect("the view owns an output lane")
            .gi_output;
        fixture
            .runtime
            .queue()
            .write_buffer(output, 0, bytes_of(&radiance));
        fixture.blend(view, grid.cell_count);
        published.push(fixture.history_full(view, grid.cell_count, 0));
    }
    let identity = [cells_id as u32, (cells_id >> 32) as u32];
    assert_eq!(
        published,
        [
            [identity[0], identity[1], 1, 1],
            [identity[0], identity[1], 2, 1],
            [identity[0], identity[1], 3, 1],
        ],
        "the same world point accumulates instead of restarting"
    );

    // One metre to the side is a different point, hence a different identity:
    // the slot is reused, the history is not.
    let moved = cell_table(grid, [1.0, 0.0, 0.0]);
    let inputs = ExtractedLightingInputs {
        surfaces: vec![surface([1.0, 0.0, 0.0], [0.5, 0.5, 0.5])],
        surface_material_indices: vec![0],
        trace_scene: Some(scene(moved.surface_ids.clone(), GI_MAX_RAYS_PER_CELL)),
        ..Default::default()
    };
    fixture
        .lighting
        .prepare_with_gi_cells(&plan(), &inputs, Some(&moved), false, 4, &fixture.runtime)
        .expect("the moved cell frame prepares");
    fixture.lighting.prepare_view_lanes(&[view], &fixture.runtime);
    let output = fixture
        .lighting
        .pass_for_view(&plan(), view)
        .expect("the view owns an output lane")
        .gi_output;
    fixture
        .runtime
        .queue()
        .write_buffer(output, 0, bytes_of(&radiance));
    assert_eq!(
        fixture.gi_word(),
        [grid.cells_x, grid.cells_y, grid.cell_count, grid.cell_size],
        "the moved frame still publishes the whole grid"
    );
    fixture.blend(view, grid.cell_count);
    assert_eq!(
        fixture.history_full(view, grid.cell_count, 0),
        [
            moved.surface_ids[0] as u32,
            (moved.surface_ids[0] >> 32) as u32,
            1,
            1,
        ],
        "a moved world point restarts the history in the reused slot"
    );
}

/// A dense cell table whose first cell is a receiver at `position`; every other
/// cell is background.
fn cell_table(grid: GiCellGrid, position: [f32; 3]) -> GiCellSurfaces {
    let samples: Vec<_> = (0..grid.cell_count)
        .map(|cell| {
            if cell == 0 {
                sample(cell, position, [0.8, 0.2, 0.2], true)
            } else {
                sample(cell, [0.0; 3], [0.0; 3], false)
            }
        })
        .collect();
    GiCellSurfaces::from_samples(&samples, grid).expect("the table matches the grid")
}
